# test_dsl_runner.py
# A small test harness for Neural Network DSL
# Put this file in the same folder as Project_DSL.py, dsl_to_keras.py, dsl_semantic.py, format_errors.py
# Run with: python test_dsl_runner.py

from Project_DSL import run
from dsl_semantic import validate_model
from dsl_to_keras import build_keras_model_from_ast
import re
import os

tests = [
    ("Simple Dense layers", "Dense(units=128, activation='relu') -> Dense(units=10, activation='softmax')"),
    ("CNN model", "Conv2D(filters=32, kernel_size=[3,3], activation='relu', input_shape=[28,28,1]) -> MaxPooling2D(pool_size=2) -> Flatten() -> Dense(units=10, activation='softmax')"),
    ("LSTM model", "LSTM(units=64, return_sequences=true, input_shape=[10,16]) -> Dropout(rate=0.2) -> Dense(units=1, activation='sigmoid')"),
    ("Complex parameters", "Dense(units=256, activation='relu') -> BatchNormalization() -> Dropout(rate=0.3)"),
    ("Invalid syntax", "Dense(units=128 activation='relu')"),  # Missing comma (intentional test)
    ("Invalid layer", "InvalidLayer(units=128)"),  # Unknown layer type (intentional test)
]

def _sanitize_filename(s: str) -> str:
    # safe file name from title
    s = s.strip().lower()
    s = re.sub(r'\s+', '_', s)
    s = re.sub(r'[^0-9a-zA-Z_.-]', '', s)
    return s or "model"

def run_test(title, txt, idx):
    ast, err = run(f'<test-{idx}>', txt)
    if err:
        try:
            print("  Parser error:", err.as_string())
        except Exception:
            print("  Parser error:", err)
        return

    print("  Parsed AST:")
    print("  ", ast)

    ok, sem_errs = validate_model(ast)
    if not ok:
        print("  Semantic errors:")
        for e in sem_errs:
            print("   -", e)
        return
    else:
        print("  Semantic check: OK")

    # build keras model
    try:
        model = build_keras_model_from_ast(ast)
        print("  Keras model built. Summary:")
        model.summary()

        # prepare output filename (one file per test, avoid overwriting)
        fname = f"model_preview_{_sanitize_filename(title)}_{idx}.keras"
        # make sure we don't accidentally write into read-only places
        outpath = os.path.join(os.getcwd(), fname)
        model.save(outpath)
        print(f"  Saved model to {outpath}")
    except Exception as e:
        print("  Error while building/compiling model:", e)

if __name__ == "__main__":
    for i, (title, txt) in enumerate(tests, start=1):
        print("=== TEST:", title, "===")
        run_test(title, txt, i)
        print()
