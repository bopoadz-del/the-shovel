"""Sandbox Block - a pre-flight check of code, read as text.

It runs nothing. Code is run in one place: the locked child process of
``app.core.sandbox_process`` (the ``run_code`` tool, the ``code`` block and
``formula_executor_v2``).
"""
from typing import Dict

from app.core.universal_base import UniversalBlock


class SandboxBlock(UniversalBlock):
    """Reads a piece of code as text and names what in it reaches outside a
    calculation (a file, a process, the network, a text run as code) and a
    loop with no way out. Actions: ``check_safety`` (also what a bare
    ``{"code": ...}`` gets) and ``validate_code``."""
    auto_validate = False
    name = "sandbox"
    version = "2.0.0"
    requires = ["memory", "config"]
    layer = 1  # Security layer
    tags = ["security", "sandbox", "enterprise"]
    default_config: Dict = {}

    async def process(self, input_data: Dict, params: Dict = None) -> Dict:
        action = (params or {}).get("action") or (input_data.get("action") if isinstance(input_data, dict) else None)
        # A bare {"code": ...} payload is the pre-flight check itself.
        if action is None and isinstance(input_data, dict) and input_data.get("code"):
            action = "check_safety"
        if action == "validate_code":
            return await self._validate_code(input_data)
        if action == "check_safety":
            return await self._check_safety(input_data)
        return {"error": f"Unknown action: {action}"}

    async def _validate_code(self, data: Dict) -> Dict:
        """Static analysis of code before execution"""
        code = data.get("code", "")
        language = data.get("language", "python")
        
        violations = []
        warnings = []
        
        if language == "python":
            # Check for dangerous patterns
            dangerous_patterns = {
                "__import__": "Dynamic import detected",
                "eval(": "eval() usage detected",
                "exec(": "exec() usage detected",
                "compile(": "compile() usage detected",
                "subprocess": "Subprocess usage detected",
                "os.system": "System command detected",
                "open(": "File operation detected",
                "socket": "Network socket detected",
                "urllib": "Network access detected"
            }
            
            for pattern, message in dangerous_patterns.items():
                if pattern in code:
                    violations.append({"pattern": pattern, "message": message})
            
            # Check for infinite loop indicators
            if "while True:" in code and "break" not in code:
                warnings.append("Potential infinite loop (while True without break)")
            
            # Check for recursion
            if code.count("def ") > 0 and "(self" not in code:
                func_name = code.split("def ")[1].split("(")[0].strip()
                if func_name in code.split("def ")[1]:
                    warnings.append(f"Potential recursion in {func_name}")
        
        return {
            "safe": len(violations) == 0,
            "violations": violations,
            "warnings": warnings,
            "language": language
        }

    async def _check_safety(self, data: Dict) -> Dict:
        """Quick safety check"""
        validation = await self._validate_code(data)
        return {
            "safe": validation["safe"],
            "score": 100 - len(validation["violations"]) * 20 - len(validation["warnings"]) * 5,
            "violations": validation["violations"],
            "warnings": validation["warnings"]
        }

    def health(self) -> Dict:
        return {"name": self.name, "version": self.version}
