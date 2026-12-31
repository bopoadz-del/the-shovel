"""mut.py <repo> <path> <fn> <kind> <pytest args...>: one mutant by the gate's own rule; says KILLED or SURVIVED"""
import sys,ast,subprocess,importlib.util
from pathlib import Path
repo,path,fn,kind,*args=sys.argv[1:]
sp=importlib.util.spec_from_file_location("mg",f"{repo}/scripts/mutation_gate.py"); mg=importlib.util.module_from_spec(sp); sys.modules["mg"]=mg; sp.loader.exec_module(mg)
f=Path(repo)/path; src=f.read_text(); t=ast.parse(src)
n=[x for x in ast.walk(t) if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) and x.name==fn][0]
assert mg.mutate(n,kind),"no such mutant"
try:
    f.write_text(ast.unparse(t)); r=subprocess.run([sys.executable,"-m","pytest","-q","-x","-p","no:cacheprovider",*args],cwd=repo,capture_output=True,text=True)
finally: f.write_text(src)
print("KILLED" if r.returncode==1 else f"SURVIVED rc={r.returncode}",fn,kind,r.stdout.strip().splitlines()[-1][:120])
