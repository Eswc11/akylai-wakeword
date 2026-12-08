# Round 11 (Colab cell): рецепт r10 (local_r10.py --nv vc,clone) + позитивы «дальнее поле» и «гул голосов».
# Слабое место — дальнее поле (farfield) и фоновая речь (babble). Аугментация делается здесь, в Colab:
#   far: эхо комнаты (OpenSLR 28 RIR: medium/large room + real), затухание 0.1-0.6, шум SNR 0-15 дБ;
#   bab: 3-6 говорящих (Common Voice ky, не тестовые дикторы) SNR 0-10 дБ, эхо с p=0.5.
# Drive: MyDrive/akylai_fix/{akylai_upload.zip, r5, r9, r10, r11}. VARIANTS: [(name, max_negative_weight, layer)].
VARIANTS = globals().get('VARIANTS') or [('akylai_r11_w1010', 10, 64)]
import os, pathlib, shutil, subprocess, zipfile, io, random, glob, yaml, numpy as np
from google.colab import drive
drive.mount('/content/drive')
DRIVE = pathlib.Path('/content/drive/MyDrive/akylai_fix'); RES = DRIVE / 'results'
R5, R9, R10, R11 = DRIVE / 'r5', DRIVE / 'r9', DRIVE / 'r10', DRIVE / 'r11'
DATA = pathlib.Path('/content/data'); DATA.mkdir(exist_ok=True)
os.chdir('/content')
if not pathlib.Path('/content/openww-AkylAi').exists():
    subprocess.run('git clone -q https://github.com/thezholdoshbekov/openww-AkylAi.git', shell=True, check=True)
if not pathlib.Path('/content/upload/data').exists():
    subprocess.run(f'unzip -oq {DRIVE}/akylai_upload.zip -d /content/upload', shell=True, check=True)
    subprocess.run('cp -r /content/upload/scripts/training/* /content/openww-AkylAi/training/', shell=True, check=True)
os.chdir('/content/openww-AkylAi')
subprocess.run("sed -i 's/opset_version=13)/opset_version=13, dynamo=False)/' openwakeword/train.py", shell=True)
subprocess.run('pip -q install --no-deps -e .', shell=True, check=True)
subprocess.run('pip -q install onnxruntime ai-edge-litert tqdm scipy scikit-learn requests torchinfo torchmetrics '
               'speechbrain audiomentations torch-audiomentations acoustics mutagen pronouncing onnx pyyaml soundfile librosa', shell=True, check=True)
import openwakeword.utils; openwakeword.utils.download_models()
from huggingface_hub import hf_hub_download
REPO = 'davidscripka/openwakeword_features'
ACAV = hf_hub_download(REPO, 'openwakeword_features_ACAV100M_2000_hrs_16bit.npy', repo_type='dataset', local_dir=str(DATA))
VAL = hf_hub_download(REPO, 'validation_set_features.npy', repo_type='dataset', local_dir=str(DATA))

# ---------- аугментация «дальнее поле» и «гул» (кэш на Drive: r11/feat_far.npy, feat_bab.npy) ----------
SR, N = 16000, 32000
if not ((R11 / 'feat_far.npy').exists() and (R11 / 'feat_bab.npy').exists()):
    import soundfile as sf, librosa
    from scipy.signal import fftconvolve
    from openwakeword.data import create_fixed_size_clip
    from openwakeword.utils import AudioFeatures
    if not pathlib.Path('/content/RIRS_NOISES').exists():
        subprocess.run('wget -q https://www.openslr.org/resources/28/rirs_noises.zip -O /content/rirs.zip && '
                       'unzip -q /content/rirs.zip -d /content && rm /content/rirs.zip', shell=True, check=True)
    rirs = (glob.glob('/content/RIRS_NOISES/simulated_rirs/mediumroom/**/*.wav', recursive=True)
            + glob.glob('/content/RIRS_NOISES/simulated_rirs/largeroom/**/*.wav', recursive=True)
            + [p for p in glob.glob('/content/RIRS_NOISES/real_rirs_isotropic_noises/*.wav') if 'noise' not in os.path.basename(p)])
    pnoise = glob.glob('/content/RIRS_NOISES/pointsource_noises/*.wav')
    print('rirs', len(rirs), 'point noises', len(pnoise), flush=True)
    rng = np.random.default_rng(11); random.seed(11)

    def load_rir():
        r, sr = sf.read(random.choice(rirs), dtype='float32', always_2d=True)
        r = r[:, random.randrange(r.shape[1])]
        if sr != SR: r = librosa.resample(r, orig_sr=sr, target_sr=SR)
        return r / (np.abs(r).max() + 1e-9)

    def reverb(x, r):
        k = int(np.argmax(np.abs(r)))
        y = fftconvolve(x, r)[k:k + len(x)]
        return y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))

    def mix(x, n, snr):
        px, pn = np.mean(x ** 2) + 1e-9, np.mean(n ** 2) + 1e-9
        return x + n * np.sqrt(px / (pn * 10 ** (snr / 10)))

    def seg(src, n):
        if len(src) < n: src = np.tile(src, n // max(1, len(src)) + 1)
        i = random.randrange(len(src) - n + 1); return src[i:i + n]

    bab_src = []
    with zipfile.ZipFile(R11 / 'babble.zip') as z:
        for nm in z.namelist():
            open('/tmp/b.mp3', 'wb').write(z.read(nm))
            try:
                y, _ = librosa.load('/tmp/b.mp3', sr=SR); y = librosa.effects.trim(y, top_db=30)[0]
                if len(y) > SR: bab_src.append(y.astype(np.float32))
            except Exception:
                pass
    pn_src = []
    for p in pnoise:
        y, sr = sf.read(p, dtype='float32', always_2d=True); y = y[:, 0]
        if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        if len(y) > 1600: pn_src.append(y)
    print('babble speakers', len(bab_src), flush=True)

    clips = []
    for zp in sorted(R11.glob('pos_*.zip')):
        with zipfile.ZipFile(zp) as z:
            for nm in z.namelist():
                x, sr = sf.read(io.BytesIO(z.read(nm)), dtype='float32')
                if x.ndim > 1: x = x.mean(1)
                if sr != SR: x = librosa.resample(x, orig_sr=sr, target_sr=SR)
                clips.append(x[-N:])
    print('positive clips', len(clips), flush=True)

    def far(x):
        y = create_fixed_size_clip(x, N, SR)
        y = reverb(y, load_rir())
        noise = seg(random.choice(pn_src if random.random() < 0.5 else bab_src), N)
        y = mix(y, noise, rng.uniform(0, 15))
        return y / (np.abs(y).max() + 1e-9) * rng.uniform(0.1, 0.6)

    def bab(x):
        y = create_fixed_size_clip(x, N, SR)
        r = load_rir() if random.random() < 0.5 else None
        if r is not None: y = reverb(y, r)
        noise = sum(seg(random.choice(bab_src), N) * rng.uniform(0.5, 1.0) for _ in range(random.randint(3, 6)))
        if r is not None: noise = reverb(noise, r)
        y = mix(y, noise, rng.uniform(0, 10))
        return y / (np.abs(y).max() + 1e-9) * rng.uniform(0.2, 0.9)

    F = AudioFeatures(device='cpu', ncpu=os.cpu_count())
    for name, fn in (('far', far), ('bab', bab)):
        arr = np.stack([(np.clip(fn(c), -1, 1) * 32767).astype(np.int16) for c in clips])
        feats = F.embed_clips(arr, batch_size=128, ncpu=os.cpu_count())
        np.save(R11 / f'feat_{name}.npy', feats.astype(np.float16)); print(name, feats.shape, flush=True)

# ---------- данные (рецепт r10 = local_r10.py --nv vc,clone) ----------
UP = pathlib.Path('/content/upload/data')
L = lambda p: np.load(p).astype(np.float32)
P = lambda pre, R: np.concatenate([L(p) for p in sorted(R.glob(pre + '_part*.npy'))])
noisy = np.concatenate([L(R5 / f'noisy_part{i}.npy') for i in range(4)])
cl_pos, cl_neg = P('p9', R9), P('n9', R9)                                   # клоны команды (cloned.parquet)
nv_pos = np.concatenate([P('p10', R10), P('p11', R11)])                    # kNN-VC + наши клоны akylai.com
nv_neg = np.concatenate([P('n10', R10), P('n11', R11)])
far_pos, bab_pos = L(R11 / 'feat_far.npy'), L(R11 / 'feat_bab.npy')
FAR = globals().get('FAR', 1)
pos = np.concatenate([nv_pos, cl_pos, L(UP / 'positive_features_train.npy'), noisy, noisy] + [far_pos, bab_pos] * FAR)
mined, mined_cv = L(R5 / 'negative_features_train_mined.npy'), L(R5 / 'negative_features_train_mined_cv.npy')
neg = np.concatenate([L(UP / 'negative_features_train.npy')] + [mined] * 4 + [mined_cv] * 4 + [cl_neg, nv_neg])
print('far', far_pos.shape, 'bab', bab_pos.shape, 'pos', pos.shape, 'neg', neg.shape, flush=True)

for name, w, layer in VARIANTS:
    if (RES / f'{name}.onnx').exists():
        print('уже есть', name); continue
    out = pathlib.Path(f'/content/oww/{name}'); feat = out / name; feat.mkdir(parents=True, exist_ok=True)
    import scipy.io.wavfile as _wf
    (feat / 'positive_test').mkdir(exist_ok=True)
    for _i in range(20):   # train.py берёт длину клипа из wav: 20000 -> total_length 32000 (2 с)
        _wf.write(str(feat / 'positive_test' / f'dummy_{_i}.wav'), 16000, np.zeros(20000, np.int16))
    np.save(feat / 'positive_features_train.npy', pos); np.save(feat / 'negative_features_train.npy', neg)
    for f in ('positive_features_test.npy', 'negative_features_test.npy'):
        if not (feat / f).exists(): os.symlink(UP / f, feat / f)
    cfg = yaml.safe_load(open('training/akylai_fix/akylai_fix.yml'))
    cfg.update(model_name=name, output_dir=str(out), false_positive_validation_data_path=VAL,
               feature_data_files={'ACAV100M_sample': ACAV},
               batch_n_per_class={'ACAV100M_sample': 1024, 'adversarial_negative': 50, 'positive': 50},
               max_negative_weight=w, layer_size=layer, target_false_positives_per_hour=1000000)
    yml = out / 'cfg.yml'; yaml.safe_dump(cfg, open(yml, 'w'), allow_unicode=True)
    shutil.copy(yml, RES / f'{name}.cfg.yml')
    print('=== обучение', name, flush=True)
    subprocess.run(['python', 'openwakeword/train.py', '--training_config', str(yml), '--train_model'],
                   stdout=open(out / 'train.log', 'w'), stderr=subprocess.STDOUT)
    onnx = out / f'{name}.onnx'
    if onnx.exists():
        shutil.copy(onnx, RES / onnx.name); shutil.copy(out / 'train.log', RES / f'{name}.log')
        print('  сохранено на Drive:', RES / onnx.name, flush=True)
    else:
        print('  !! нет onnx, хвост лога:'); print(open(out / 'train.log').read()[-2000:])
print('R11 DONE', flush=True)
