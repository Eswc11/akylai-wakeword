# Round 5 (Colab cell): r4 recipe + Common Voice mined + KaniTTS pos/neg.
# Extras live on Drive: MyDrive/akylai_fix/r5/*.npy. Base data: MyDrive/akylai_fix/akylai_upload.zip.
# Set VARIANTS before running: list of (name, max_negative_weight, layer_size).
VARIANTS = globals().get('VARIANTS') or [('akylai_r5_w1010', 10, 64)]
import os, pathlib, shutil, subprocess, yaml, numpy as np
from google.colab import drive
drive.mount('/content/drive')
DRIVE = pathlib.Path('/content/drive/MyDrive/akylai_fix'); RES = DRIVE / 'results'; R5 = DRIVE / 'r5'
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
               'speechbrain audiomentations torch-audiomentations acoustics mutagen pronouncing onnx pyyaml soundfile', shell=True, check=True)
import openwakeword.utils; openwakeword.utils.download_models()
from huggingface_hub import hf_hub_download
REPO = 'davidscripka/openwakeword_features'
ACAV = hf_hub_download(REPO, 'openwakeword_features_ACAV100M_2000_hrs_16bit.npy', repo_type='dataset', local_dir=str(DATA))
VAL = hf_hub_download(REPO, 'validation_set_features.npy', repo_type='dataset', local_dir=str(DATA))

UP = pathlib.Path('/content/upload/data')
L = lambda p: np.load(p)
noisy = np.concatenate([L(R5 / f'noisy_part{i}.npy') for i in range(4)])
kani_neg = np.concatenate([L(R5 / 'negative_features_train_kani_a.npy'), L(R5 / 'negative_features_train_kani_b.npy')])
pos = np.concatenate([L(UP / 'positive_features_train.npy'), noisy, noisy, L(R5 / 'positive_features_train_kani.npy')])
mined, mined_cv = L(R5 / 'negative_features_train_mined.npy'), L(R5 / 'negative_features_train_mined_cv.npy')
neg = np.concatenate([L(UP / 'negative_features_train.npy')] + [mined] * 4 + [mined_cv] * 4 + [kani_neg] * 2)
print('pos', pos.shape, 'neg', neg.shape, flush=True)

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
print('R5 DONE', flush=True)
