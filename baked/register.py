from swifth3.worker import install
from swifth3.transfer import READY, ENABLED
from swifth3.h3_direct_ffv1 import ProjectSwiftSaveH3FFV1, available

NODE_CLASS_MAPPINGS=install()
if ENABLED.is_set():
    READY.set()
if available():
    NODE_CLASS_MAPPINGS['ProjectSwiftSaveH3FFV1']=ProjectSwiftSaveH3FFV1
