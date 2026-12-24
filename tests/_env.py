"""A throw-away data folder and no outside services, before config is imported."""
import atexit, os, shutil, tempfile

if "BOOKHAWK_TEST" not in os.environ:
    d = tempfile.mkdtemp(prefix="bookhawk-test-")
    atexit.register(shutil.rmtree, d, True)
    for k in [k for k in os.environ if k.startswith("BOOKHAWK_")]:
        os.environ.pop(k)
    os.environ.update(BOOKHAWK_TEST="1", BOOKHAWK_DATA=d, BOOKHAWK_LANG="en", BOOKHAWK_DNB="0", BOOKHAWK_OPENLIBRARY="0", BOOKHAWK_MODEL_URL="http://127.0.0.1:9/v1", BOOKHAWK_HOLDS_DIR=d + "/none")
