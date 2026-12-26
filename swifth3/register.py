NODE_CLASS_MAPPINGS={}
try:
    from swifth3.worker import install
    NODE_CLASS_MAPPINGS.update(install())
except Exception as exc:
    print('Using standard H3 provider:',type(exc).__name__,str(exc)[:100],flush=True)
