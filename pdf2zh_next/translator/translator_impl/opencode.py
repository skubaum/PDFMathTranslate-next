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


class OpenCodeTranslator(BaseLocalAgentTranslator):
    """Tradutor que usa o CLI local do OpenCode (opencode run)."""

    name = "opencode"

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
    ):
        cfg = settings.translate_engine_settings
        super().__init__(
            settings,
            rate_limiter,
            binary_path=cfg.opencode_path,
            model=cfg.opencode_model,
            timeout=cfg.opencode_timeout,
            extra_cache_params={},
        )
        self.pdf2zh_next_recommended_qps = 4
        self.pdf2zh_next_recommended_pool_max_workers = 2

    def _invoke_agent(self, prompt: str, work_dir) -> str:
        args = [
            self.binary_path,
            "run",
            "--format",
            "json",
            "--auto",
        ]
        if self.model:
            args.extend(["--model", self.model])
        args.append(prompt)

        returncode, stdout, stderr = run_cli_command(
            args, timeout=self.timeout, cwd=work_dir
        )
        text_parts: list[str] = []
        errors: list[str] = []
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
            event_type = event.get("type")
            if event_type == "text":
                part = event.get("part") or {}
                text = part.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            elif event_type == "message":
                text = event.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            elif event_type == "error":
                err = event.get("error")
                if isinstance(err, dict):
                    errors.append(str(err.get("message") or err))
                else:
                    errors.append(str(err or event.get("message") or "erro do OpenCode"))
            elif event_type == "tool_use":
                part = event.get("part") or {}
                logger.debug("OpenCode usou ferramenta: %s", part.get("tool"))

        if returncode != 0:
            detail = (stderr or "\n".join(errors) or stdout).strip()[:1000]
            raise LocalAgentError(
                f"OpenCode CLI retornou codigo {returncode}: {detail}"
            )
        if errors:
            raise LocalAgentError("OpenCode CLI retornou erro: " + "; ".join(errors))
        result = "".join(text_parts).strip()
        if not result:
            detail = (stderr or stdout).strip()[:1000]
            raise LocalAgentError(f"OpenCode CLI nao retornou traducao: {detail}")
        return result
