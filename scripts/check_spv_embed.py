#!/usr/bin/env python3
"""Verify the embedded SPIR-V in build binaries matches the shaders.

Compiles every shader in src/rv_vk_spv.h fresh (glslc or
glslangValidator) and byte-compares against the header contents.
"""
import os
import re
import shutil
import subprocess
import sys

hdr = open('src/rv_vk_spv.h').read()
bin_ = open('build/rivulet', 'rb').read() if os.path.exists('build/rivulet') else b''

names = re.findall(r'rv_vk_matvec_([a-z0-9_]+)_spv_data\[\] = \{', hdr)
ok_all = True
for name in names:
    m = re.search(r'rv_vk_matvec_%s_spv_data\[\] = \{(.*?)\};' % name, hdr, re.S)
    data = bytes(int(b, 16) for b in re.findall(r'0x([0-9a-f]{2})', m.group(1)))
    sh = 'shaders/rv_vk_matvec_%s.comp' % name
    tmp = '/tmp/_chk_%s.spv' % name
    if shutil.which('glslc'):
        r = subprocess.run(['glslc', '--target-env=vulkan1.1', '-O', sh, '-o', tmp],
                           capture_output=True)
    elif shutil.which('glslangValidator'):
        r = subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.1',
                            '-o', tmp, sh], capture_output=True)
    else:
        print("no shader compiler found")
        sys.exit(1)
    if r.returncode != 0:
        print("%s: compile FAIL\n%s" % (name, r.stderr.decode()[:400]))
        ok_all = False
        continue
    now = open(tmp, 'rb').read()
    os.remove(tmp)
    same = (now == data)
    in_bin = data[100:140] in bin_
    print("%s: len=%d  embedded-in-binary=%s  header==fresh=%s"
          % (name, len(data), in_bin, same))
    if not same:
        ok_all = False
print("SPV EMBED: OK" if ok_all else "SPV EMBED: STALE/MISMATCH")
