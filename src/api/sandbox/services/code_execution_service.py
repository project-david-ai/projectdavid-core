import ast
import asyncio
import os
import re
import shutil
import tempfile
import textwrap
import time
import traceback

from dotenv import load_dotenv
from fastapi import WebSocket
from sandbox.services.core_artifacts import create_workspace, upload_artifact
from sandbox.services.logging_service import LoggingUtility

load_dotenv()


class StreamingCodeExecutionHandler:
    def __init__(
        self,
        owner_id: str,
        *,
        framed_stdout: bool = False,
        artifact_upload_token: str | None = None,
    ):
        self.logging_utility = LoggingUtility()
        self.active_processes = {}

        # ───────────────────────── DIRS ──────────────────────────
        self.root_dir = os.getcwd()
        self.owner_id = owner_id
        self.framed_stdout = framed_stdout
        self.artifact_upload_token = artifact_upload_token
        self.artifact_upload_failed = False
        self.generated_files_dir = create_workspace(
            os.path.join(self.root_dir, "account_executions"), owner_id
        )
        self.mpl_cache_dir = os.path.abspath(os.path.join(self.root_dir, "mpl_cache"))

        os.makedirs(self.generated_files_dir, exist_ok=True)
        os.makedirs(self.mpl_cache_dir, exist_ok=True)

        os.environ["MPLCONFIGDIR"] = self.mpl_cache_dir
        self.last_executed_script_path = None

        # ───────────────────────── FIREJAIL ──────────────────────
        disable_firejail = os.getenv("DISABLE_FIREJAIL", "false").lower() == "true"
        self.security_profile = {
            "firejail_args": (
                []
                if os.name == "nt" or disable_firejail
                else [
                    f"--private={self.generated_files_dir}",
                    "--noprofile",
                    "--nogroups",
                    "--nosound",
                    "--notv",
                    "--seccomp",
                    "--caps.drop=all",
                    "--net",
                    "--env=PYTHONPATH",
                ]
            )
        }

        # Standard imports provided to every script
        self.required_imports = (
            "import asyncio\n"
            "import math\n"
            "import time\n"
            "import os\n"
            "from datetime import datetime\n"
        )

    def normalize_code(self, code: str) -> str:
        """
        Cleans and normalizes code.
        REMOVED: aggressive manual indentation rebuilding (caused syntax errors).
        ADDED: Markdown stripping and smart-quote fixing.
        """
        # 1. Strip Markdown code blocks
        code = re.sub(r"^```python\s*", "", code, flags=re.MULTILINE | re.IGNORECASE)
        code = re.sub(r"^```\s*", "", code, flags=re.MULTILINE)
        code = re.sub(r"```$", "", code, flags=re.MULTILINE)

        # 2. Fix Smart Quotes and Math symbols
        replacements = {
            "\u201c": '"',
            "\u201d": '"',
            "\u2018": "'",
            "\u2019": "'",
            "\u00b2": "**2",
            "^": "**",
            "\u21d2": "->",
            "\u00d7": "*",
            "\u00f7": "/",
        }
        for k, v in replacements.items():
            code = code.replace(k, v)

        # 3. Remove non-printable characters (except newlines/tabs)
        code = re.sub(r"[^\x00-\x7F]+", "", code)

        # 4. Dedent (Fixes indentation if the LLM tabbed the whole block)
        code = textwrap.dedent(code).strip()

        # 5. Check if it's a single expression (e.g., "1+1") and wrap in print
        if "\n" not in code and not code.startswith("print"):
            # Simple heuristic: if it looks like a function call or math
            if re.match(r"^[\w\.]+\s*\(.*\)\s*$", code) or re.search(r"[+\-*/]", code):
                try:
                    ast.parse(code)  # Check if valid
                    code = f"print({code})"
                except SyntaxError:
                    pass

        return self.required_imports + "\n" + code

    async def execute_code_streaming(
        self, websocket: WebSocket, code: str, user_id: str
    ) -> None:
        tmp_path = None
        try:
            if user_id != self.owner_id:
                raise ValueError("Sandbox execution owner mismatch.")
            full_code = self.normalize_code(code)

            # Syntax Check before execution
            try:
                ast.parse(full_code)
            except SyntaxError as e:
                error_msg = traceback.format_exception_only(type(e), e)
                # Send the raw error so the LLM knows exactly which line failed
                await websocket.send_json(
                    {"error": f"Syntax Error during validation:\n{''.join(error_msg)}"}
                )
                return

            if not self._validate_code_security(full_code):
                await websocket.send_json(
                    {
                        "error": "Security violation: Forbidden import or command detected."
                    }
                )
                return

            execution_id = f"{user_id}-{int(time.time() * 1000)}"

            # Create temp file in the generated_files directory
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False, dir=self.generated_files_dir
            ) as tmp:
                tmp.write(full_code)
                tmp_path = tmp.name

            self.last_executed_script_path = tmp_path

            cmd = (
                ["python3", "-u", tmp_path]
                if (os.name == "nt" or os.getenv("DISABLE_FIREJAIL") == "true")
                else [
                    "firejail",
                    *self.security_profile["firejail_args"],
                    "python3",
                    "-u",
                    tmp_path,
                ]
            )

            # Generated Python must not inherit the Sandbox service credentials.
            child_env = {
                key: value
                for key, value in os.environ.items()
                if key
                in {
                    "PATH",
                    "HOME",
                    "USER",
                    "LOGNAME",
                    "LANG",
                    "PYTHONPATH",
                    "MPLCONFIGDIR",
                    "LD_LIBRARY_PATH",
                    "SYSTEMROOT",
                    "WINDIR",
                    "TEMP",
                    "TMP",
                    "TMPDIR",
                    "VIRTUAL_ENV",
                    "CONDA_PREFIX",
                }
                or key.startswith("LC_")
            }
            # Execution
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=self.generated_files_dir,  # Ensures files save to the right place
                env=child_env,
            )

            self.active_processes[execution_id] = proc
            await self._stream_process_output(proc, websocket, execution_id)

            # Upload files
            uploaded_files = await self._upload_generated_files(user_id=user_id)
            if self.artifact_upload_failed:
                await websocket.send_json(
                    {
                        "error": "One or more generated artifacts could not be registered."
                    }
                )

            await websocket.send_json(
                {
                    "status": "complete",
                    "execution_id": execution_id,
                    "uploaded_files": uploaded_files,
                }
            )
        except Exception as e:
            self.logging_utility.error("Execution failed: %s", str(e))
            try:
                await websocket.send_json({"error": f"System Error: {str(e)}"})
            except Exception:
                pass
        finally:
            # Cleanup
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            self.last_executed_script_path = None
            try:
                os.rmdir(self.generated_files_dir)
            except OSError:
                pass
            try:
                await websocket.close()
            except Exception:
                pass

    async def _stream_process_output(
        self, proc, websocket: WebSocket, execution_id: str
    ) -> None:
        try:
            while True:
                line = await asyncio.wait_for(proc.stdout.readline(), timeout=30)
                if not line:
                    break
                # Stream logs back to client
                content = line.decode(errors="replace")
                if self.framed_stdout:
                    await websocket.send_json({"type": "stdout", "content": content})
                else:
                    # Preserve the existing protocol for standalone legacy clients.
                    await websocket.send_text(content)

            await websocket.send_json(
                {
                    "status": "process_complete",
                    "exit_code": await proc.wait(),
                    "execution_id": execution_id,
                }
            )
        except asyncio.TimeoutError:
            proc.terminate()
            await websocket.send_json({"error": "Execution timed out (30s limit)."})
        except Exception as e:
            self.logging_utility.error("Stream error: %s", str(e))
            proc.terminate()
        finally:
            self.active_processes.pop(execution_id, None)

    def _validate_code_security(self, code: str) -> bool:
        # Regex to catch malicious intent
        blocked = [
            r"(__import__|exec|eval|input)\s*\(",
            r"(subprocess|os|sys)\.(system|popen|run|spawn|exec)",
            r"shutil\.(rmtree|move)",  # Prevent deleting system files
            r"asyncio\.(create_subprocess|run_in_executor)",
            r"import\s+(sys|ctypes)",  # Allow os, but block sys/ctypes
        ]
        return not any(re.search(p, code) for p in blocked)

    async def _upload_generated_files(self, user_id: str) -> list:
        uploaded_files = []

        async def upload_single_file(filename, file_path):
            if os.path.islink(file_path) or not os.path.isfile(file_path):
                return None
            try:
                if self.artifact_upload_token is not None:
                    return await upload_artifact(
                        user_id,
                        filename,
                        file_path,
                        upload_token=self.artifact_upload_token,
                    )
                return await upload_artifact(user_id, filename, file_path)
            except Exception:
                if self.artifact_upload_token is not None:
                    self.artifact_upload_failed = True
                self.logging_utility.warning(
                    "Sandbox artifact upload failed: %s", filename
                )
                return None

        tasks = []
        if os.path.exists(self.generated_files_dir):
            for fname in os.listdir(self.generated_files_dir):
                fpath = os.path.join(self.generated_files_dir, fname)

                # Skip the running script
                if self.last_executed_script_path and os.path.abspath(
                    fpath
                ) == os.path.abspath(self.last_executed_script_path):
                    continue

                if os.path.isfile(fpath):
                    tasks.append(upload_single_file(fname, fpath))

        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, dict) and res:
                    uploaded_files.append(res)

        # Aggressive Cleanup of generated files after upload
        if os.path.exists(self.generated_files_dir):
            for fname in os.listdir(self.generated_files_dir):
                fpath = os.path.join(self.generated_files_dir, fname)
                try:
                    if os.path.isfile(fpath) or os.path.islink(fpath):
                        os.remove(fpath)
                    elif os.path.isdir(fpath):
                        shutil.rmtree(fpath)
                except Exception:
                    pass

        return uploaded_files
