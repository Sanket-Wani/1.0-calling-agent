import asyncio
import json
import logging
import os
import ssl
import certifi
from typing import Optional

from dotenv import load_dotenv

# Patch SSL before any network import
_orig_ssl = ssl.create_default_context
def _certifi_ssl(purpose=ssl.Purpose.SERVER_AUTH, **kwargs):
    if not kwargs.get("cafile") and not kwargs.get("capath") and not kwargs.get("cadata"):
        kwargs["cafile"] = certifi.where()
    return _orig_ssl(purpose, **kwargs)
ssl.create_default_context = _certifi_ssl

from livekit import agents, api, rtc
from livekit.agents import Agent, AgentSession, RoomInputOptions
try:
    from livekit.agents import RoomOptions as _RoomOptions
    _HAS_ROOM_OPTIONS = True
except ImportError:
    _HAS_ROOM_OPTIONS = False
from livekit.plugins import noise_cancellation, silero

from db import init_db, log_error, get_enabled_tools
from prompts import build_prompt
from tools import AppointmentTools

load_dotenv(".env")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("outbound-agent")

SIP_DOMAIN = os.getenv("VOBIZ_SIP_DOMAIN", "")


async def _log(level: str, msg: str, detail: str = "") -> None:
    if level == "info":      logger.info(msg)
    elif level == "warning": logger.warning(msg)
    else:                    logger.error(msg)
    try:
        await log_error("agent", msg, detail, level)
    except Exception:
        pass


def load_db_settings_to_env() -> None:
    """Load Supabase settings table into os.environ before worker starts."""
    url = os.getenv("SUPABASE_URL", "")
    key = os.getenv("SUPABASE_SERVICE_KEY", "")
    if not url or not key:
        return
    try:
        from supabase import create_client
        client = create_client(url, key)
        result = client.table("settings").select("key, value").execute()
        for row in (result.data or []):
            if row.get("value"):
                os.environ[row["key"]] = row["value"]
    except Exception as exc:
        logger.warning("Could not load settings from Supabase: %s", exc)


# ── Import Google plugin paths ───────────────────────────────────────────────
_google_realtime = None
_google_beta_realtime = None
_google_llm = None
_google_tts = None

try:
    from livekit.plugins import google as _gp
    try:
        _google_realtime = _gp.realtime.RealtimeModel
        logger.info("Loaded google.realtime.RealtimeModel (stable path)")
    except AttributeError:
        pass
    try:
        _google_beta_realtime = _gp.beta.realtime.RealtimeModel
        logger.info("Loaded google.beta.realtime.RealtimeModel (beta path)")
    except AttributeError:
        pass
    try:
        _google_llm = _gp.LLM
        _google_tts = _gp.TTS
    except AttributeError:
        pass
except ImportError:
    logger.warning("livekit-plugins-google not installed")

_deepgram_stt = None
try:
    from livekit.plugins import deepgram as _dg
    _deepgram_stt = _dg.STT
except ImportError:
    pass


# ── Session factory ──────────────────────────────────────────────────────────

def _build_session(tools: list, system_prompt: str) -> AgentSession:
    """
    Build AgentSession with Gemini Live or pipeline fallback.

    CRITICAL SILENCE-PREVENTION CONFIG — all 3 required:
    1. SessionResumptionConfig(transparent=True) — auto-reconnects on timeout
    2. ContextWindowCompressionConfig — prevents freeze when context fills
    3. RealtimeInputConfig with EndSensitivity.END_SENSITIVITY_LOW + 2s silence
    """
    use_realtime = os.getenv("USE_GEMINI_REALTIME", "true").lower() == "true"
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-live-preview")
    voice = os.getenv("GEMINI_TTS_VOICE", "Aoede")
    api_key = os.getenv("GOOGLE_API_KEY", "")

    realtime_cls = _google_beta_realtime or _google_realtime

    if use_realtime and realtime_cls and api_key:
        try:
            from google.genai import types as _gt

            session_resumption = _gt.SessionResumptionConfig(transparent=True)
            context_window_compression = _gt.ContextWindowCompressionConfig(
                trigger_tokens=25600,
                sliding_window=_gt.SlidingWindow(target_tokens=12800),
            )
            realtime_input_config = _gt.RealtimeInputConfig(
                automatic_activity_detection=_gt.AutomaticActivityDetection(
                    end_of_speech_sensitivity=_gt.EndSensitivity.END_SENSITIVITY_LOW,
                    silence_duration_ms=500,
                    prefix_padding_ms=200,
                ),
            )

            kwargs = dict(
                model=model_name,
                voice=voice,
                api_key=api_key,
                instructions=system_prompt,
                temperature=0.8,
            )
            # Add silence-prevention configs — names may vary by plugin version
            for k, v in [
                ("session_resumption", session_resumption),
                ("context_window_compression", context_window_compression),
                ("realtime_input_config", realtime_input_config),
            ]:
                try:
                    kwargs[k] = v
                except Exception:
                    pass

            try:
                rt_model = realtime_cls(**kwargs)
            except TypeError:
                # Fall back: drop unknown kwargs and retry
                safe_kwargs = {k: v for k, v in kwargs.items() if k in ("model", "voice", "api_key", "instructions", "temperature")}
                rt_model = realtime_cls(**safe_kwargs)

            logger.info("Built Gemini Live realtime session (model=%s voice=%s)", model_name, voice)
            return AgentSession(llm=rt_model, tools=tools)
        except Exception as exc:
            logger.error("Failed to build Gemini Live session: %s — falling back to pipeline", exc)

    # ── Pipeline fallback (Deepgram STT + Gemini LLM + Google TTS) ──────────
    if _google_llm and _deepgram_stt:
        try:
            stt = _deepgram_stt(api_key=os.getenv("DEEPGRAM_API_KEY", ""))
            llm_inst = _google_llm(model="gemini-2.0-flash", api_key=api_key)
            tts_inst = _google_tts(voice=voice) if _google_tts else None
            vad = silero.VAD.load()
            logger.info("Built pipeline session (Deepgram STT + Gemini LLM + Google TTS)")
            return AgentSession(stt=stt, llm=llm_inst, tts=tts_inst, vad=vad, tools=tools)
        except Exception as exc:
            logger.error("Pipeline session build failed: %s", exc)
            raise

    raise RuntimeError("No usable AI model — install livekit-plugins-google and set GOOGLE_API_KEY")


class OutboundAssistant(Agent):
    """The agent persona — instructions are passed in dynamically."""
    def __init__(self, instructions: str):
        super().__init__(instructions=instructions, tools=[])


async def entrypoint(ctx: agents.JobContext) -> None:
    # ── Parse dispatch metadata ──────────────────────────────────────────────
    metadata: dict = {}
    raw_meta = (ctx.job.metadata or "").strip()
    if raw_meta:
        try:
            metadata = json.loads(raw_meta)
        except Exception:
            await _log("warning", f"Could not parse job metadata: {raw_meta[:200]}")

    phone_number  = metadata.get("phone_number")
    lead_name     = metadata.get("lead_name", "there")
    business_name = metadata.get("business_name", "our company")
    service_type  = metadata.get("service_type", "our service")
    custom_prompt = metadata.get("system_prompt")

    # ── Apply per-call overrides from agent profile ──────────────────────────
    if metadata.get("voice_override"):
        os.environ["GEMINI_TTS_VOICE"] = metadata["voice_override"]
    if metadata.get("model_override"):
        os.environ["GEMINI_MODEL"] = metadata["model_override"]
    enabled_tools: list = []
    if metadata.get("tools_override"):
        try:
            parsed = json.loads(metadata["tools_override"])
            if isinstance(parsed, list):
                enabled_tools = parsed
        except Exception:
            pass
    if not enabled_tools:
        try:
            enabled_tools = await get_enabled_tools()
        except Exception:
            enabled_tools = []

    system_prompt = build_prompt(
        lead_name=lead_name,
        business_name=business_name,
        service_type=service_type,
        custom_prompt=custom_prompt,
    )

    # ── Build tool context (needed before session) ───────────────────────────
    tool_ctx = AppointmentTools(ctx, phone_number=phone_number, lead_name=lead_name)

    # ── Connect to LiveKit room ──────────────────────────────────────────────
    await ctx.connect()
    await _log("info", f"Connected to LiveKit room: {ctx.room.name}")

    # ── Build session FIRST (zero-network, just object construction) ────────
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-live-preview")
    active_tools = tool_ctx.build_tool_list(enabled_tools)
    await _log("info", f"Building AI session — model={gemini_model} tools={[t.__name__ for t in active_tools]}")
    session = _build_session(tools=active_tools, system_prompt=system_prompt)

    # NEVER use close_on_disconnect=True with SIP — drops on any audio blip
    if _HAS_ROOM_OPTIONS:
        from livekit.agents import RoomOptions as _RO
        _session_kwargs = dict(
            room=ctx.room,
            agent=OutboundAssistant(instructions=system_prompt),
            room_options=_RO(
                input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVCTelephony()),
                close_on_disconnect=False,
            ),
        )
    else:
        _session_kwargs = dict(
            room=ctx.room,
            agent=OutboundAssistant(instructions=system_prompt),
            room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVCTelephony()),
        )

    # ── Dial + session.start() IN PARALLEL ──────────────────────────────────
    # Dial takes 5-15s of ringing; session.start() opens Gemini WS in 1-3s.
    # Running in parallel means zero added latency AND session is warm on pickup.
    import time as _time
    if phone_number:
        trunk_id = os.getenv("OUTBOUND_TRUNK_ID")
        if not trunk_id:
            await _log("error", "OUTBOUND_TRUNK_ID not set — cannot place outbound call")
            ctx.shutdown()
            return

        _t_start = _time.monotonic()
        await _log("info", f"Dialing {phone_number} + opening Gemini WS in parallel")

        _session_ready = asyncio.Event()
        _session_err: dict = {}

        async def _dial():
            return await ctx.api.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(
                    room_name=ctx.room.name,
                    sip_trunk_id=trunk_id,
                    sip_call_to=phone_number,
                    participant_identity=f"sip_{phone_number}",
                    wait_until_answered=True,
                )
            )

        async def _warm_session():
            try:
                await session.start(**_session_kwargs)
                _session_ready.set()
                await _log("info", f"Gemini WS ready in {(_time.monotonic()-_t_start)*1000:.0f}ms")
            except Exception as e:
                _session_err["err"] = e
                _session_ready.set()
                await _log("error", f"session.start() FAILED: {e}")

        dial_task = asyncio.create_task(_dial())
        warm_task = asyncio.create_task(_warm_session())

        try:
            await dial_task
        except Exception as exc:
            await _log("error", f"SIP dial FAILED for {phone_number}: {exc}")
            ctx.shutdown()
            return
        _t_answered = _time.monotonic()
        await _log("info", f"Call ANSWERED — ringing took {(_t_answered-_t_start):.1f}s")

        # Wait for session to be ready (may already be set) — max 8s
        try:
            await asyncio.wait_for(_session_ready.wait(), timeout=8.0)
        except asyncio.TimeoutError:
            await _log("error", "Session did not become ready within 8s of pickup")

        if _session_err:
            # Retry session.start() once on transient failure
            await _log("warning", "Retrying session.start() after failure…")
            try:
                await session.start(**_session_kwargs)
                await _log("info", "Session retry succeeded")
            except Exception as e2:
                await _log("error", f"Session retry also failed: {e2} — call will proceed without AI")
    else:
        await session.start(**_session_kwargs)
        await _log("info", "Agent session started")
        _t_answered = _time.monotonic()

    # ── Greeting kickoff — use send_realtime_input (the OFFICIAL Gemini 3.1 API) ─
    # Per Google docs: send_client_content is RESTRICTED to initial history seeding
    # in Gemini 3.1. Text updates mid-conversation must use send_realtime_input.
    # https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-live-preview
    if phone_number:
        rt_sess = None
        try:
            activity = getattr(session, "_activity", None)
            if activity is not None:
                rt_sess = getattr(activity, "realtime_llm_session", None)
        except Exception:
            rt_sess = None

        if rt_sess is None:
            await _log("error", "No realtime session available — cannot trigger greeting. Gemini Live connection failed.")
        else:
            try:
                from google.genai import types as _gt
                # send_realtime_input(text="...") is the correct Gemini 3.1 Live API
                # for triggering a model response mid-conversation. The plugin's
                # _send_client_event serializes whatever proto message we pass.
                rt_sess._send_client_event(_gt.LiveClientRealtimeInput(text="Please begin the call now with your greeting."))
                await _log("info", f"Greeting trigger sent via LiveClientRealtimeInput — pickup→trigger latency: {(_time.monotonic()-_t_answered)*1000:.0f}ms")
            except Exception as _gr_exc:
                await _log("warning", f"LiveClientRealtimeInput kickoff failed: {_gr_exc} — trying LiveClientContent fallback")
                try:
                    turns = [_gt.Content(role="user", parts=[_gt.Part(text=".")])]
                    rt_sess._send_client_event(_gt.LiveClientContent(turns=turns, turn_complete=True))
                    await _log("info", "Fallback LiveClientContent sent")
                except Exception as _fb_exc:
                    await _log("error", f"Both kickoff methods failed: {_fb_exc}")

    # ── Recording — fire-and-forget AFTER greeting (off critical path) ──────
    if phone_number:
        _aws_key    = os.getenv("S3_ACCESS_KEY_ID") or os.getenv("AWS_ACCESS_KEY_ID", "")
        _aws_secret = os.getenv("S3_SECRET_ACCESS_KEY") or os.getenv("AWS_SECRET_ACCESS_KEY", "")
        _aws_bucket = os.getenv("S3_BUCKET") or os.getenv("AWS_BUCKET_NAME", "")
        _s3_endpoint = os.getenv("S3_ENDPOINT_URL") or os.getenv("S3_ENDPOINT", "")
        _s3_region  = os.getenv("S3_REGION") or os.getenv("AWS_REGION", "ap-northeast-1")
        if _aws_key and _aws_secret and _aws_bucket:
            async def _start_recording():
                try:
                    _recording_path = f"recordings/{ctx.room.name}.ogg"
                    _egress_req = api.RoomCompositeEgressRequest(
                        room_name=ctx.room.name, audio_only=True,
                        file_outputs=[api.EncodedFileOutput(
                            file_type=api.EncodedFileType.OGG, filepath=_recording_path,
                            s3=api.S3Upload(access_key=_aws_key, secret=_aws_secret,
                                            bucket=_aws_bucket, region=_s3_region, endpoint=_s3_endpoint),
                        )],
                    )
                    _egress = await ctx.api.egress.start_room_composite_egress(_egress_req)
                    _s3_ep = _s3_endpoint.rstrip("/")
                    tool_ctx.recording_url = (f"{_s3_ep}/{_aws_bucket}/{_recording_path}"
                                               if _s3_ep else f"s3://{_aws_bucket}/{_recording_path}")
                    await _log("info", f"Recording started: egress={_egress.egress_id}")
                except Exception as _exc:
                    await _log("warning", f"Recording start failed (non-fatal): {_exc}")
            asyncio.create_task(_start_recording())

    # ── Keep session alive until SIP participant actually leaves ─────────────
    if phone_number:
        _sip_identity = f"sip_{phone_number}"
        _disconnect_event = asyncio.Event()

        def _on_participant_disconnected(participant: rtc.RemoteParticipant):
            if participant.identity == _sip_identity:
                _disconnect_event.set()
        def _on_disconnected():
            _disconnect_event.set()

        ctx.room.on("participant_disconnected", _on_participant_disconnected)
        ctx.room.on("disconnected", _on_disconnected)

        try:
            await asyncio.wait_for(_disconnect_event.wait(), timeout=3600)
        except asyncio.TimeoutError:
            await _log("warning", "Call reached 1-hour safety timeout — shutting down")

        await _log("info", f"SIP participant disconnected — ending session for {phone_number}")
        try:
            await session.aclose()
        except Exception:
            pass
    else:
        _done = asyncio.Event()
        ctx.room.on("disconnected", lambda: _done.set())
        try:
            await asyncio.wait_for(_done.wait(), timeout=3600)
        except asyncio.TimeoutError:
            pass


if __name__ == "__main__":
    init_db()
    load_db_settings_to_env()
    agents.cli.run_app(
        agents.WorkerOptions(entrypoint_fnc=entrypoint, agent_name="outbound-caller")
    )
