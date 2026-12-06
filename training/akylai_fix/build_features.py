"""Признаки для akylai_fix: рецепт аугментации команды (augment_features.py, Conservative),
фоны = MUSAN шум/музыка + живая речь, RIR = MIT.

    python training/akylai_fix/build_features.py --rounds 2     # venv_oww
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "adelya"))
import build_features as bf  # noqa: E402

bf.OWW = Path(r"D:/akylai_fix/oww/akylai_fix")
bf.BACKGROUND_DIRS = [Path(r"D:/akylai_fix/oww/backgrounds_wav")]

if __name__ == "__main__":
    # confusable_test у нас нет в OWW (тест двойников идёт через eval/), пропускаем его
    if "--only" not in sys.argv:
        sys.argv += ["--only", "positive_train", "negative_train", "positive_test", "negative_test"]
    bf.main()
