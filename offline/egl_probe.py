"""Render actual OMX geometry in a temporary EGL context. No display service changes."""
import os, sys, json, platform
from pathlib import Path
os.environ.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
import mujoco as mj
import numpy as np
from OpenGL import GL
from PIL import Image
root=Path(sys.argv[1])
m=mj.MjModel.from_xml_path(str(root/'upstream/NeuralActuator/robot/scene.xml'))
d=mj.MjData(m)
mj.mj_forward(m,d)
with mj.Renderer(m,height=240,width=384) as r:
    r.update_scene(d)
    pixels=r.render()
    assert np.std(pixels)>5
    result={k:GL.glGetString(getattr(GL,'GL_'+k)).decode() for k in ('RENDERER','VENDOR','VERSION')}
    result.update(mujoco=mj.__version__,python=platform.python_version(),backend='egl',shape=list(pixels.shape),std=float(np.std(pixels)))
    Image.fromarray(pixels).save(root/'egl-probe.png')
    (root/'egl-probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
