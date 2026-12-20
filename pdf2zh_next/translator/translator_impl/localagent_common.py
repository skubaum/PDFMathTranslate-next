from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from tenacity import before_sleep_log
from tenacity import retry
from tenacity import retry_if_exception_type
from tenacity import stop_after_attempt
from tenacity import wait_exponential

from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator

logger = logging.getLogger(__name__)

BATCH_MARKER = "## Here is the input:"
PROMPT_CACHE_VERSION = "v1"
MAX_BATCH_PROMPT_CHARS = 16000
MAX_COMMAND_PROMPT_CHARS = 28000

_CACHE_LOCK = threading.RLock()
_CMD_EXE_RE = re.compile(r'%dp0%[\\/]?([^"\r\n]+?\.(?:exe|com))', re.IGNORECASE)


class LocalAgentError(RuntimeError):
    """Erro ao executar ou interpretar a resposta de um agente local."""


class LocalAgentTimeoutError(LocalAgentError):
    """Tempo esgotado aguardando o agente local."""


def resolve_agent_binary(configured: str) -> str:
    """Resolve o executavel do agente, preferindo o .exe real a um shim .cmd."""
    raw = (configured or "").strip().strip('"')
    if not raw:
        raise FileNotFoundError("Caminho do CLI do agente esta vazio.")

    candidate: str | None = None
    if Path(raw).is_absolute() or "\\" in raw or "/" in raw:
        path = Path(raw).expanduser()
        if path.is_file():
            candidate = str(path.resolve())
        else:
            raise FileNotFoundError(f"CLI do agente nao encontrado: {raw}")
    else:
        candidate = shutil.which(raw)
        if candidate is None:
            raise FileNotFoundError(
                f"CLI '{raw}' nao encontrado no PATH. "
                "Instale o agente ou informe o caminho completo."
            )

    cpath = Path(candidate)
    if cpath.suffix.lower() in (".cmd", ".bat"):
        try:
            wrapper = cpath.read_text(encoding="utf-8", errors="ignore")
            match = _CMD_EXE_RE.search(wrapper)
            if match:
                rel = match.group(1).lstrip("\\/").replace("\\", "/")
                target = cpath.parent / rel
                if target.is_file():
                    return str(target.resolve())
        except OSError:
            pass
    return str(cpath)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_cli_command(
    cmd: list[str],
    *,
    timeout: float,
    cwd: str | Path | None = None,
) -> tuple[int, str, str]:
    """Executa um comando CLI capturando stdout/stderr em UTF-8."""
    env = os.environ.copy()
    env.setdefault("NO_COLOR", "1")
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=creationflags,
        )
    except OSError as exc:
        raise LocalAgentError(f"Falha ao executar {cmd[0]}: {exc}") from exc

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_process_tree(proc)
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        raise LocalAgentTimeoutError(
            f"Agente excedeu o timeout de {timeout:.0f}s."
        ) from exc
    return proc.returncode, stdout or "", stderr or ""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return hashlib.sha256(str(path).encode("utf-8", errors="replace")).hexdigest()


def _detect_project_root() -> Path | None:
    try:
        argv0 = Path(sys.argv[0]).resolve()
        cand = argv0.parent
        if (cand / "_pystand_static.int").exists() or (cand / "pdf2zh.exe").exists():
            return cand
    except Exception:
        pass
    try:
        here = Path(__file__).resolve()
        for parent in here.parents:
            if parent.name == "site-packages":
                root = parent.parent
                if (root / "site-packages").exists():
                    return root
    except Exception:
        pass
    return None


def get_structured_cache_root() -> Path:
    env = os.environ.get("PDF2ZH_TRANSLATION_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    root = _detect_project_root()
    if root is not None:
        return root / "cache" / "traducao"
    return Path.home() / ".cache" / "pdf2zh_next" / "traducao"


def _sanitize_component(value: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return (cleaned or "default")[:max_len]


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("<json>"):
        cleaned = cleaned[6:]
    if cleaned.endswith("</json>"):
        cleaned = cleaned[:-7]
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _extract_json_value(text: str):
    cleaned = _strip_json_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def parse_batch_prompt(prompt: str) -> tuple[str, list[dict]] | None:
    """Reconhece o prompt JSON em lote gerado pelo BabelDOC."""
    if not prompt or BATCH_MARKER not in prompt:
        return None
    idx = prompt.rfind(BATCH_MARKER)
    prefix = prompt[: idx + len(BATCH_MARKER)]
    rest = prompt[idx + len(BATCH_MARKER) :].strip()
    data = _extract_json_value(rest)
    if not isinstance(data, list) or not data:
        return None
    for item in data:
        if not isinstance(item, dict) or "id" not in item:
            return None
        if not isinstance(item.get("input"), str):
            return None
    return prefix, data


def parse_batch_output(output: str) -> list[dict] | None:
    data = _extract_json_value(output)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return None
    result = []
    for item in data:
        if not isinstance(item, dict) or "id" not in item:
            return None
        if not isinstance(item.get("output"), str):
            return None
        result.append({"id": item["id"], "output": item["output"]})
    return result


class BaseLocalAgentTranslator(BaseTranslator):
    """Base para tradutores que usam um CLI de agente local (OpenCode, agy...)."""

    batch_max_tokens = 600
    batch_max_paragraphs = 12

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
        *,
        binary_path: str,
        model: str | None,
        timeout: str | float,
        extra_cache_params: dict | None = None,
    ):
        super().__init__(settings, rate_limiter)
        self.settings = settings
        self.model = (model or "").strip()
        self.timeout = float(timeout)
        self.binary_path = resolve_agent_binary(binary_path)
        self._cache_file: Path | None = None

        self.add_cache_impact_parameters("model", self.model or "default")
        self.add_cache_impact_parameters("agent_prompt_version", PROMPT_CACHE_VERSION)
        self.add_cache_impact_parameters("timeout", self.timeout)
        for key, value in (extra_cache_params or {}).items():
            self.add_cache_impact_parameters(key, value)
        self._context_key = self._compute_context_key(extra_cache_params or {})

    def test_connection(self) -> None:
        returncode, stdout, stderr = run_cli_command(
            [self.binary_path, "--version"], timeout=20
        )
        if returncode != 0:
            detail = (stderr or stdout).strip()[:500]
            raise ValueError(
                f"Falha ao verificar CLI de agente '{self.binary_path}': {detail}"
            )
        logger.info("Agente local disponivel: %s (%s)", self.binary_path, stdout.strip())

    def set_input_file(self, input_file: str | Path) -> None:
        source = Path(input_file).expanduser()
        try:
            source = source.resolve()
        except OSError:
            pass
        self._source_file = source
        self._source_sha256 = _sha256_file(source)
        pdf_hash = self._source_sha256[:12]
        stem = _sanitize_component(source.stem, max_len=60)
        lang_pair = _sanitize_component(f"{self.lang_in}-{self.lang_out}", max_len=40)
        model_slug = _sanitize_component(self.model or "default", max_len=60)
        cache_root = get_structured_cache_root()
        self._cache_file = (
            cache_root
            / _sanitize_component(self.name, max_len=30)
            / model_slug
            / f"{stem}-{pdf_hash}.{lang_pair}.{self._context_key[:8]}.json"
        )
        logger.info("Cache estruturado de traducao: %s", self._cache_file)

    def _compute_context_key(self, extra_cache_params: dict) -> str:
        parts: dict = {
            "version": PROMPT_CACHE_VERSION,
            "engine": self.name,
            "model": self.model or "default",
            "lang_in": self.lang_in,
            "lang_out": self.lang_out,
            "extra": extra_cache_params,
        }
        translation = getattr(self.settings, "translation", None)
        if translation is not None:
            parts["custom_system_prompt"] = (
                getattr(translation, "custom_system_prompt", None) or ""
            )
            glossaries = getattr(translation, "glossaries", None) or ""
            glossary_parts = []
            for raw in str(glossaries).split(","):
                name = raw.strip()
                if not name:
                    continue
                path = Path(name)
                if path.is_file():
                    glossary_parts.append([name, _sha256_file(path)])
                else:
                    glossary_parts.append([name, "missing"])
            parts["glossaries"] = glossary_parts
        payload = json.dumps(parts, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _new_cache_document(self) -> dict:
        return {
            "version": 1,
            "source_file": str(getattr(self, "_source_file", "") or ""),
            "source_sha256": getattr(self, "_source_sha256", ""),
            "lang_in": self.lang_in,
            "lang_out": self.lang_out,
            "engine": self.name,
            "model": self.model or "default",
            "context_key": self._context_key,
            "updated_at": None,
            "segments": {},
            "plain": {},
        }

    def _read_cache_document(self) -> dict:
        doc = self._new_cache_document()
        if self._cache_file is None:
            return doc
        try:
            data = json.loads(self._cache_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return doc
        except Exception as exc:
            logger.warning(
                "Cache estruturado corrompido (%s): %s; recomecando.", self._cache_file, exc
            )
            return doc
        if not isinstance(data, dict):
            return doc
        doc.update(data)
        if not isinstance(doc.get("segments"), dict):
            doc["segments"] = {}
        if not isinstance(doc.get("plain"), dict):
            doc["plain"] = {}
        return doc

    def _write_cache_document(self, doc: dict) -> None:
        if self._cache_file is None:
            return
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        doc["updated_at"] = datetime.now().isoformat(timespec="seconds")
        tmp = self._cache_file.with_name(
            f"{self._cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        tmp.write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(tmp, self._cache_file)

    def _lookup_cached(self, kind: str, keys: list[str]) -> dict[str, str]:
        if self._cache_file is None or self.ignore_cache:
            return {}
        unique = list(dict.fromkeys(keys))
        with _CACHE_LOCK:
            doc = self._read_cache_document()
        mapping = doc.get(kind, {})
        result = {}
        for key in unique:
            value = mapping.get(key)
            if isinstance(value, str) and value.strip():
                result[key] = value
        return result

    def _store_cached(self, kind: str, updates: dict[str, str]) -> None:
        if self._cache_file is None or self.ignore_cache or not updates:
            return
        clean_updates = {
            k: v
            for k, v in updates.items()
            if isinstance(k, str) and isinstance(v, str) and v.strip()
        }
        if not clean_updates:
            return
        with _CACHE_LOCK:
            doc = self._read_cache_document()
            doc.setdefault(kind, {}).update(clean_updates)
            self._write_cache_document(doc)

    def _build_plain_prompt(self, text: str) -> str:
        return (
            "You are a professional, authentic machine translation engine.\n"
            f"Translate the following text into {self.lang_out}. "
            "Output ONLY the translation. No explanations, notes, quotes or markdown. "
            "Preserve all tags, placeholders, line breaks and punctuation exactly.\n\n"
            f"Input:\n{text}"
        )

    def _build_batch_prompt(self, prefix_marker: str, items: list[dict]) -> str:
        payload = json.dumps(items, ensure_ascii=False, indent=2)
        return f"{prefix_marker}\n\n{payload}"

    def _chunk_batch_items(
        self, prefix_marker: str, items: list[dict]
    ) -> list[list[dict]]:
        chunks: list[list[dict]] = []
        current: list[dict] = []
        for item in items:
            trial = current + [item]
            prompt = self._build_batch_prompt(prefix_marker, trial)
            if len(prompt) > MAX_BATCH_PROMPT_CHARS and current:
                chunks.append(current)
                current = [item]
            else:
                current = trial
        if current:
            chunks.append(current)
        return chunks

    def _format_batch_output(self, items: list[dict], results: dict[str, str]) -> str:
        output = []
        for item in items:
            source = item["input"]
            if source not in results:
                raise LocalAgentError(
                    f"Traducao ausente para o segmento id={item.get('id')}."
                )
            output.append({"id": item["id"], "output": results[source]})
        return json.dumps(output, ensure_ascii=False)

    def _plain_prompt_guard(self, prompt: str) -> None:
        if len(prompt) > MAX_COMMAND_PROMPT_CHARS:
            raise LocalAgentError(
                f"Prompt com {len(prompt)} caracteres excede o limite seguro de linha de comando."
            )

    def _call_agent(self, prompt: str) -> str:
        self._plain_prompt_guard(prompt)
        work_dir = Path(tempfile.gettempdir()) / "pdf2zh_next_agent_work" / self.name
        work_dir.mkdir(parents=True, exist_ok=True)
        return self._invoke_agent(prompt, work_dir).strip()

    @retry(
        retry=retry_if_exception_type(LocalAgentError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=15),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _invoke_with_retry(self, prompt: str) -> str:
        return self._call_agent(prompt)

    @retry(
        retry=retry_if_exception_type(LocalAgentError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=15),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _invoke_batch_with_retry(self, prompt: str) -> list[dict]:
        raw = self._call_agent(prompt)
        parsed = parse_batch_output(raw)
        if parsed is None:
            raise LocalAgentError(
                "O agente nao retornou um JSON de traducao valido (lista com id/output)."
            )
        return parsed

    def do_translate(self, text, rate_limit_params: dict = None) -> str:
        if text is None:
            return ""
        cached = self._lookup_cached("plain", [text])
        if text in cached:
            return cached[text]
        prompt = self._build_plain_prompt(text)
        result = self._invoke_with_retry(prompt).strip()
        result = _strip_json_fences(result)
        if result:
            self._store_cached("plain", {text: result})
        return result

    def do_llm_translate(self, text, rate_limit_params: dict = None):
        if text is None:
            return None

        parsed_prompt = parse_batch_prompt(text)
        if parsed_prompt is None:
            return self._invoke_with_retry(text)

        prefix_marker, items = parsed_prompt
        sources = [item["input"] for item in items]
        cached = self._lookup_cached("segments", sources)
        results: dict[str, str] = {src: cached[src] for src in sources if src in cached}
        missing_items = [item for item in items if item["input"] not in cached]

        if not missing_items:
            logger.info(
                "Cache estruturado: %d/%d segmentos reutilizados (sem chamar o agente).",
                len(items),
                len(items),
            )
            return self._format_batch_output(items, results)

        if cached:
            logger.info(
                "Cache estruturado: %d/%d segmentos reutilizados; %d restantes.",
                len(cached),
                len(sources),
                len(missing_items),
            )

        for chunk in self._chunk_batch_items(prefix_marker, missing_items):
            chunk_prompt = self._build_batch_prompt(prefix_marker, chunk)
            parsed_output = self._invoke_batch_with_retry(chunk_prompt)
            by_id = {str(entry["id"]): entry["output"] for entry in parsed_output}
            updates: dict[str, str] = {}
            for item in chunk:
                translated = by_id.get(str(item["id"]))
                if translated is None:
                    raise LocalAgentError(
                        f"Agente nao retornou o id {item.get('id')} da traducao."
                    )
                results[item["input"]] = translated
                updates[item["input"]] = translated
            self._store_cached("segments", updates)

        return self._format_batch_output(items, results)

    def _invoke_agent(self, prompt: str, work_dir: Path) -> str:
        raise NotImplementedError
