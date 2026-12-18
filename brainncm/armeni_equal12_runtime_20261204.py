"""Fresh native-sensor 12ADA+12temporal candidate; no fitted port weights."""
import inspect
import textwrap

from . import principled_runtime as base
from .direct_o768_p05_runtime import Models as P05Models
from .future_o768_equal_12_20261125 import EqualMixedPrefix

FAMILY='ARMENI_NATIVE_EQUAL12_CC05_NOAUX'


def native_initializer():
    source=textwrap.dedent(inspect.getsource(base.Models.__init__))
    old='def __init__(self, family, seed, root, vocabulary, device):'
    if source.count(old)!=1 or source.count('in_channels=306,')!=1:
        raise ValueError('Original fresh initializer changed')
    source=source.replace(old,'def __init__(self, family, seed, root, vocabulary, device, native_channels):')
    source=source.replace('in_channels=306,','in_channels=native_channels,')
    namespace=dict(vars(base));exec(compile(source,'<armeni-native-fresh-initializer>','exec'),namespace)
    return namespace['__init__']


class Models(P05Models):
    def __init__(self,family,seed,root,vocabulary,device,*,native_channels,channel_names):
        if (family!=FAMILY or not isinstance(native_channels,int) or native_channels<=0
                or len(channel_names)!=native_channels or len(set(channel_names))!=native_channels):
            raise ValueError('Registered native channel names/count required')
        native_initializer()(self,'O768',seed,root,vocabulary,device,native_channels)
        self.family=family;self.native_channels=native_channels;self.channel_names=list(channel_names)
        self.bridge=EqualMixedPrefix(seed).to(device);self.head=None
        self.groups={'conformer':list(self.encoder.parameters()),'bridge':list(self.bridge.parameters()),
                     'decoder':list(self.decoder.parameters())}
        self.modules=[self.encoder,self.bridge,self.decoder]
        ids=[id(p) for group in self.groups.values() for p in group]
        if len(ids)!=len(set(ids)) or self.t5 or not self.encoder.mode=='ordered':
            raise ValueError('Native NCM recipe/parameter boundary changed')

    def predict(self,signals,lengths):
        if signals.ndim!=3 or signals.shape[1]!=self.native_channels:
            raise ValueError('No implicit306padding, truncation or sensor remapping')
        return super().predict(signals,lengths)
