#!/usr/bin/env python3
"""Check whether build/test_vk embeds the current spv shader bytes."""
import re
import os
import subprocess

hdr = open('src/rv_vk_spv.h').read()
bin_ = open('build/test_vk', 'rb').read()

env = dict(os.environ, PATH=os.environ['PATH'] + ':/home/z/vk-root/usr/bin',
           LD_LIBRARY_PATH='/home/z/vk-root/usr/lib/x86_64-linux-gnu')

for name in ('f32', 'f16', 'q8_0'):
    m = re.search(r'rv_vk_matvec_%s_spv_data\[\] = \{(.*?)\};' % name,
                  hdr, re.S)
    data = bytes(int(b, 16) for b in re.findall(r'0x([0-9a-f]{2})', m.group(1)))
    marker = data[100:140]
    r = subprocess.run(['glslc', '--target-env=vulkan1.1', '-O',
                        'shaders/rv_vk_matvec_%s.comp' % name, '-o', '/tmp/now.spv'],
                       env=env, capture_output=True)
    now = open('/tmp/now.spv', 'rb').read()
    print("%s: len=%d  embedded-in-binary=%s  header==fresh=%s"
          % (name, len(data), marker in bin_, now == data))
