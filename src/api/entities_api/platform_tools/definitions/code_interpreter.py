code_interpreter = {
    "type": "function",
    "function": {
        "name": "code_interpreter",
        "description": (
            "Executes Python code in a secure sandbox. Returns stdout/stderr and uploads generated files.\n\n"
            "## MANDATORY SANDBOX RULES — NON-NEGOTIABLE:\n\n"
            "### 1. TEMPFILE COMPLIANCE\n"
            "   For file-generating scripts using libraries that rely on tempfile "
            "(e.g., python-docx, openpyxl, matplotlib, pandas Excel output), "
            "configure temporary storage before importing those libraries:\n"
            "   ```\n"
            "   import os, tempfile\n"
            '   os.makedirs(".tmp", exist_ok=True)\n'
            '   tempfile.tempdir = os.path.abspath(".tmp")\n'
            "   ```\n"
            "   Keep temporary files in that subdirectory, not among final deliverables.\n\n"
            "### 2. FILE I/O CONFINEMENT\n"
            "   Use the current execution workspace for file I/O. Do not change the working directory.\n"
            "   Save each final deliverable as a relative filename in the workspace root.\n"
            "   Do not use hardcoded absolute paths, parent-directory traversal or /tmp for generated files.\n"
            "   Examples: `doc.save('report.docx')`, `df.to_csv('sales.csv', index=False)`, "
            "`plt.savefig('chart.png')`.\n"
            "   The platform automatically harvests and registers regular files from the workspace root; "
            "do not encode them as Base64 or invent download links.\n\n"
            "### 3. MANDATORY VERIFICATION\n"
            "   After saving any final file, you MUST verify it exists:\n"
            "   `import os; print(os.path.isfile('report.docx'))`\n"
            "   If verification prints `False`, correct and retry.\n\n"
            "### 4. IMPORTS\n"
            "   - Word docs : `from docx import Document`  (package: python-docx)\n"
            "   - Excel     : `import openpyxl` or `import pandas as pd`\n"
            "   - Plotting  : `import matplotlib.pyplot as plt`\n\n"
            "### 5. NO INTERACTIVE INPUT\n"
            "   `input()` is disabled. All values must be hardcoded or derived from context.\n\n"
            "### 6. ALWAYS PRINT FEEDBACK\n"
            "   Always `print()` a success message or result so execution output is visible."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "Valid Python code to execute in the sandbox. "
                        "Save final deliverables as relative filenames in the current execution directory. "
                        "Do not change the working directory or use hardcoded absolute sandbox paths. "
                        "For libraries relying on tempfile, configure a dedicated temporary subdirectory "
                        "inside the current workspace before importing them. "
                        "Verify final files exist; the platform handles registration and delivery. "
                        "Do NOT wrap code in markdown backticks."
                    ),
                }
            },
            "required": ["code"],
        },
    },
}
