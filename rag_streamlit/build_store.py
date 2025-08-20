# build_store.py
from main_utils import prepare_documents, EMB_MODEL

PDF_FOLDER = "policies"    # change if needed
prepare_documents(PDF_FOLDER, EMB_MODEL)
