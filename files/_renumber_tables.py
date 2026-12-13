"""把第4章表14-19、第5章表20-22 重排为表17-22 / 表23-25，为4.1.4 腾出表14-16。

从大到小替换，避免新旧编号碰撞。执行前请确认工作区干净（可 git checkout 回退）。
"""
import io
import re

CH4 = '论文/chapter04_results.md'
CH5 = '论文/chapter05_system.md'


def shift(path, pairs):
    s = io.open(path, encoding='utf-8').read()
    total = 0
    for old, new in pairs:
        s, n = re.subn(r'表\s*%d(?!\d)' % old, '表%d' % new, s)
        total += n
        print(f'  {path}: 表{old} -> 表{new}  ({n} 处)')
    io.open(path, 'w', encoding='utf-8').write(s)
    print(f'{path} 共 {total} 处')


if __name__ == '__main__':
    # 第4章: 19->22, 18->21, 17->20, 16->19, 15->18, 14->17
    shift(CH4, [(19, 22), (18, 21), (17, 20), (16, 19), (15, 18), (14, 17)])
    # 第5章: 22->25, 21->24, 20->23
    shift(CH5, [(22, 25), (21, 24), (20, 23)])
