"""Non-executing scalar metadata inspection of our own Torch ZIP archives."""
import collections
import io
import pickle
import zipfile


class Opaque:
    def __new__(cls, *args, **kwargs): return object.__new__(cls)
    def __init__(self, *args, **kwargs): pass
    def __setstate__(self, state): pass


class MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        # No Torch/NumPy reducers or arbitrary functions are executed.
        return Opaque

    def persistent_load(self, identity): return Opaque()


def read_metadata(path):
    with open(path, 'rb') as stream:
        inode=__import__('os').fstat(stream.fileno()).st_ino
        with zipfile.ZipFile(stream) as archive:
            names=[n for n in archive.namelist() if n.endswith('/data.pkl')]
            if len(names)!=1: raise ValueError('Expected one Torch metadata record')
            record=archive.getinfo(names[0])
            if record.file_size>64*1024**2: raise ValueError('Unexpectedly large metadata')
            value=MetadataUnpickler(io.BytesIO(archive.read(names[0]))).load()
    if not isinstance(value, dict): raise ValueError('Expected checkpoint mapping')
    return value, inode
