"""Build a separate Linux launcher from the unmodified project files. No upstream edits."""
from pathlib import Path
import difflib, hashlib, os, shutil, subprocess
kit=Path(__file__).resolve().parents[1]
base=Path(os.environ['NA_RUNS_DIR']).resolve()
out=base/'linux-kit'
rev='3926da3d8631fbe7d7f42ac6f6d116608a001d03'
assert subprocess.check_output(['git','-C',base/'source','rev-parse','HEAD'],text=True).strip()==rev
assert (base/'.na-py310/bin/python').exists()
def change(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
def replace_block(s,start,end,new):
    i=s.index(start);j=s.index(end,i)
    return change(s,s[i:j],new+'\n')
a=(kit/'run_wsl.sh').read_text()
a=replace_block(a,'if [[ -x /usr/lib/wsl/lib/nvidia-smi','for cmd in git',"""if [[ ! -c /dev/nvidiactl || ! -c /dev/nvidia$GPU ]]; then
  echo 'Native NVIDIA Linux device missing' >&2
  exit 1
fi""")
a=change(a,'print(\'Loaded\',lib)',"""print('Loaded',lib)
assert ctypes.CDLL('libcuda.so.1').cuInit(0)==0, 'cuInit failed'""")
a=change(a,'# WSL2 launcher.', '# Native Linux copy.')
a=change(a,'if [[ "$MODE" == check ]]; then','''[[ -x "$ENVROOT/bin/python" ]] || { echo "Create the dedicated venv first." >&2; exit 1; }
if [[ "$MODE" == check ]]; then''')
b=(kit/'run_r1.sh').read_text()
b=replace_block(b,'git init -q upstream','test "$(git -C upstream rev-parse HEAD)',"""test "$(git -C "$BASE/source" rev-parse HEAD)" = "$REV"
git -C "$BASE/source" -c core.autocrlf=false worktree add --detach "$RUN/upstream" "$REV"
git -C upstream diff --exit-code HEAD -- NeuralActuator""")
b=replace_block(b,'  curl --fail','  printf \'%s  %s',"""  cp "$BASE/weights/$name" "checkpoints/$name.part" """.rstrip())
b=change(b,'mkdir -p outputs checkpoints','''mkdir -p outputs checkpoints "$RUN/extra_weights"
for f in omx_pick_place.pkl omx_weight_all.pkl so101_weight_extended.pkl so101_weight_residual.pkl; do
  cp "$BASE/weights/$f" "$RUN/extra_weights/$f"
done
(cd "$BASE/weights" && sha256sum -c "$KIT/weights.sha256")''')
out.mkdir(exist_ok=False)
(out/'offline').mkdir()
for pat in ('*.py','*.sha256','csv_git_blobs.txt','run_r2.sh','audit','reports','daily','offline/*.py'):
    for p in kit.glob(pat):
        (out/p.relative_to(kit)).symlink_to(p)
shutil.copy2(kit/'offline/serial.sh',out/'offline/serial.sh')
diff=[]
for name,body in [('run_wsl.sh',a),('run_r1.sh',b)]:
    original=(kit/name).read_text()
    (out/name).write_text(body)
    subprocess.run(['bash','-n',out/name],check=True)
    diff.extend(difflib.unified_diff(original.splitlines(True),body.splitlines(True),fromfile='a/'+name,tofile='b/'+name))
patch=''.join(diff)
(base/'records/linux.patch').write_text(patch)
if (kit/'native/linux.patch').exists():assert patch==(kit/'native/linux.patch').read_text()
print(out,hashlib.sha256(patch.encode()).hexdigest())
