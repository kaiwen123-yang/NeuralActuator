"""Block on Linux file events. No cron entry, scheduler or timer."""
from common import *
import ctypes,struct
CLOSE=0x8
MODIFY=0x2
MOVED=0x80
class Changes:
    def __init__(self):
        self.lib=ctypes.CDLL(None,use_errno=True)
        self.fd=self.lib.inotify_init1(os.O_CLOEXEC)
        if self.fd<0:raise OSError(ctypes.get_errno(),'inotify_init1')
    def add(self,path,mask):
        ident=self.lib.inotify_add_watch(self.fd,os.fsencode(path),mask)
        if ident<0:raise OSError(ctypes.get_errno(),str(path))
        return ident
    def take(self):
        data=os.read(self.fd,65536)
        i=0
        while i<len(data):
            wd,mask,_,length=struct.unpack_from('iIII',data,i);i+=16
            name=data[i:i+length].split(b'\0')[0].decode(errors='replace')
            i+=length
            yield wd,mask,name
if __name__=='__main__':
    channel=Changes()
    channel.add(STATE,MOVED)
    ready=STATE/'report-ready.json'
    def emit():
        if not ready.exists():return
        r=read(ready)
        print(json.dumps(r),flush=True)
        if r.get('end'):sys.exit(0)
    emit()
    while True:
        for wd,mask,name in channel.take():
            if name==ready.name:emit()
