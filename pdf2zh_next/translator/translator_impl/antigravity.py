import json
import logging

from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.translator_impl.localagent_common import (
    BaseLocalAgentTranslator,
)
from pdf2zh_next.translator.translator_impl.localagent_common import LocalAgentError
from pdf2zh_next.translator.translator_impl.localagent_common import run_cli_command

logger = logging.getLogger(__name__)


class AntigravityTranslator(BaseLocalAgentTranslator):
    """Tradutor que usa o CLI local do Antigravity (agy)."""

    name = "antigravity"

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
    ):
        cfg = settings.translate_engine_settings
        self.effort = cfg.antigravity_effort
        super().__init__(
            settings,
            rate_limiter,
            binary_path=cfg.antigravity_path,
            model=cfg.antigravity_model,
            timeout=cfg.antigravity_timeout,
            extra_cache_params={"effort": self.effort},
        )
        self.pdf2zh_next_recommended_qps = 4
        self.pdf2zh_next_recommended_pool_max_workers = 2

    def _invoke_agent(self, prompt: str, work_dir) -> str:
        args = [
            self.binary_path,
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--effort",
            self.effort,
        ]
        if self.model:
            args.extend(["--model", self.model])
        args.extend(["-p", prompt])

        returncode, stdout, stderr = run_cli_command(
            args, timeout=self.timeout, cwd=work_dir
        )
        final_result = None
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("event") == "result" and isinstance(
                event.get("result"), dict
            ):
                final_result = event["result"]
            elif event.get("event") == "step_update":
                step = event.get("step_update") or {}
                if step.get("step_type") == "tool" and step.get("tool_name"):
                    logger.debug("Antigravity usou ferramenta: %s", step.get("tool_name"))

        if final_result is not None:
            if final_result.get("status") == "SUCCESS":
                response = str(final_result.get("response") or "").strip()
                if response:
                    return response
                raise LocalAgentError(
                    "Antigravity CLI retornou sucesso sem texto de traducao."
                )
            detail = str(
                final_result.get("error")
                or final_result.get("status")
                or "erro desconhecido"
            )
            raise LocalAgentError(f"Antigravity CLI falhou: {detail[:1000]}")

        if returncode != 0:
            detail = (stderr or stdout).strip()[:1000]
            raise LocalAgentError(
                f"Antigravity CLI retornou codigo {returncode}: {detail}"
            )
        detail = (stderr or stdout).strip()[:1000]
        raise LocalAgentError(f"Antigravity CLI nao retornou resultado: {detail}")
