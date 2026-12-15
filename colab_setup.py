# ===== DERMAGUARD — SET UP ON ANY NEW COMPUTER (Google Colab, CPU is fine) =====
# 1) Open https://colab.research.google.com -> New notebook
# 2) Drag BOTH files onto the Files panel (left):  dermaguard_v2.zip  and  DermaGuard_SMARTSCAPE_models.zip
#    (optional) also drag any metadata.csv so age/sex/site are looked up automatically
# 3) Paste this whole file into one cell and press Shift+Enter. No training, no dataset download.
import os, glob, time, zipfile
while not (glob.glob('/content/dermaguard_v2*.zip') and glob.glob('/content/DermaGuard_SMARTSCAPE_models*.zip')):
    print('waiting for dermaguard_v2.zip and DermaGuard_SMARTSCAPE_models.zip in the Files panel...'); time.sleep(15)
Z, M = glob.glob('/content/dermaguard_v2*.zip')[0], glob.glob('/content/DermaGuard_SMARTSCAPE_models*.zip')[0]
for f in (Z, M):
    while True:
        try: zipfile.ZipFile(f).testzip(); break
        except Exception: print('upload still in progress:', os.path.basename(f)); time.sleep(10)
!rm -rf /content/dermaguard && unzip -qo "{Z}" -d /content && cd /content/dermaguard && pip install -q -e . gradio
!mkdir -p /content/dg_out && unzip -qo "{M}" -d /content/dg_out && ls /content/dg_out /content/dg_out/artifacts
%cd /content/dermaguard
print("\nInstalled. Hidden test later:  !dermaguard predict-test --config configs/default.yaml --config /content/dg_out/quality_calibrated.yaml "
      "--config /content/dg_out/speed.yaml --checkpoint /content/dg_out/m1_effb3/diagnosis_agent.pt --artifacts /content/dg_out/artifacts "
      "--images TEST_IMAGES_DIR --csv TEST_METADATA.csv --out /content/dg_out/hidden_test --team SMARTSCAPE\n")
# ---- launch the live demo app (permanent upload button) ----
import sys, os, glob, json, subprocess, shutil
sys.path.insert(0, '/content/dermaguard/src')
[sys.modules.pop(k) for k in list(sys.modules) if k == 'dermaguard' or k.startswith('dermaguard.')]
from dermaguard.panel import render_case
import pandas as pd, gradio as gr

O = '/content/dg_out'
PHOTOS = '/content/demo_photos'; os.makedirs(PHOTOS, exist_ok=True)
META = {}
for _csv in glob.glob('/content/data/**/*.csv', recursive=True) + glob.glob('/content/test/**/*.csv', recursive=True) + glob.glob('/content/*.csv'):
    try:
        _d = pd.read_csv(_csv)
        if 'image_id' in _d.columns:
            for _r in _d.to_dict('records'): META[str(_r['image_id'])] = _r
    except Exception: pass
print(f'Metadata available for {len(META)} image ids')
def _ok(x): return x is not None and str(x).strip().lower() not in ('', 'nan', 'unknown', 'none', 'auto')

def analyse_one(path, age_in, sex_in, site_in):
    name = os.path.basename(path); stem = name.rsplit('.', 1)[0]
    r = META.get(stem, {})
    age = age_in if _ok(age_in) else r.get('age')
    sex = sex_in if _ok(sex_in) else r.get('sex')
    site = site_in if _ok(site_in) else r.get('localization')
    cmd = ['dermaguard', 'predict', '--config', 'configs/default.yaml', '--config', f'{O}/quality_calibrated.yaml',
           '--config', f'{O}/speed.yaml', '--checkpoint', f'{O}/m1_effb3/diagnosis_agent.pt', '--artifacts', f'{O}/artifacts',
           '--gradcam', '/content/cams', '--json', '/content/cams/last.json']
    for k, v in (('--age', age), ('--sex', sex), ('--site', site)):
        if _ok(v): cmd += [k, str(v)]
    res = subprocess.run(cmd + [path], cwd='/content/dermaguard', capture_output=True, text=True)
    if res.returncode != 0:
        return f'<pre style="color:#f87171">{name}: error\n{res.stderr[-1500:]}</pre>'
    src = 'from metadata CSV' if r else 'no metadata row found: A4 flags missing fields'
    case = json.load(open('/content/cams/last.json'))[0]
    return (f'<div style="color:#6b7280;margin-top:10px">{name}: age={age} · sex={sex} · site={site} ({src})</div>'
            + render_case(case, path, f'/content/cams/{stem}_gradcam.jpg'))

def analyse(files, age, sex, site):
    if not files:
        return '<b>Upload one or more skin photos first.</b>'
    out = []
    for f in files:
        src = f if isinstance(f, str) else f.name
        dst = os.path.join(PHOTOS, os.path.basename(src)); shutil.copy(src, dst)
        out.append(analyse_one(dst, age, sex, site))
    return ''.join(out)

with gr.Blocks(title='DermaGuard') as app:
    gr.Markdown('## DermaGuard · six-agent skin lesion screening & triage\nUpload dermoscopic photo(s), optionally add patient details '
                '(left blank = looked up from metadata CSV by image id), then press **Analyse**.')
    with gr.Row():
        files = gr.File(label='Skin photo(s) — .jpg / .png', file_count='multiple', file_types=['image'])
        with gr.Column():
            age = gr.Textbox(label='Age (optional)', placeholder='auto from CSV')
            sex = gr.Dropdown(['auto', 'male', 'female'], value='auto', label='Sex')
            site = gr.Textbox(label='Lesion site (optional)', placeholder='auto from CSV, e.g. back')
            btn = gr.Button('Analyse', variant='primary')
    result = gr.HTML()
    btn.click(analyse, [files, age, sex, site], result)
gr.close_all()
app.launch(share=True, inline=False, prevent_thread_lock=True, quiet=True)
print("\n>>> OPEN THE DEMO APP HERE:", app.share_url, "\n")
