#!/usr/bin/env python3
"""One-time publication cleanup. Local measurements and source modules are never deleted."""
import argparse
import re
import shutil
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ['numpy', 'scipy', 'pandas', 'matplotlib', 'mujoco', 'mediapipe', 'PySide6', 'pyqtgraph']
OPENCV = ['opencv-contrib-python', 'opencv-python', 'opencv-contrib-python-headless', 'opencv-python-headless']


def versions():
    out = []
    for name in DEPS:
        out.append(f'{name}=={metadata.version(name)}')
    installed = []
    for name in OPENCV:
        try:
            installed.append((name, metadata.version(name)))
        except metadata.PackageNotFoundError:
            pass
    if not installed:
        raise ValueError('OpenCV не установлен в текущем Python-окружении.')
    if len(installed) > 1:
        print('Внимание: несколько OpenCV-пакетов; в requirements оставлен один:', installed[0][0], 'из', installed)
    out.append('=='.join(installed[0]))
    return '# Основные зависимости из рабочего окружения проекта.\n' + '\n'.join(out) + '\n'


def archive(path, root=ROOT):
    if not path.is_file():
        return
    target = root / '.local_archive' / path.relative_to(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    n = 1
    while target.exists():
        target = target.with_name(path.name + f'.{n}')
        n += 1
    shutil.move(str(path), str(target))
    print('Archived:', path.relative_to(root))


def prepare(root, repo=None):
    for name in ('arm_motion_lab.py', 'armbench/imu.py', 'models/arm_3d.xml', 'hardware/ArmMotionIMU/ArmMotionIMU.kicad_sch', 'tools/camera_accuracy_panel.py'):
        if not (root / name).is_file():
            raise SystemExit(f'Не найден {name}. Нужна полная локальная версия проекта.')
    if repo is not None and not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise SystemExit('Формат --repo: OWNER/ArmMotionLab')
    for name in ('results/camera_offset/metrics.json', 'results/tnt15/benchmark/frozen_config.json'):
        if not (root / name).is_file():
            raise SystemExit(f'Не найден необходимый небольшой файл: {name}')
    # Validate dependencies before moving any documents.
    try:
        requirements = versions()
    except (metadata.PackageNotFoundError, ValueError) as e:
        raise SystemExit(f'Активируй рабочий .venv и повтори запуск: {e}') from e
    # Merge, do not overwrite existing gitignore rules.
    release_ignore = root / 'gitignore.release'
    dest_ignore = root / '.gitignore'
    if release_ignore.exists():
        new = release_ignore.read_text(encoding='utf-8').strip()
        old = dest_ignore.read_text(encoding='utf-8').strip() if dest_ignore.exists() else ''
        if new not in old:
            if dest_ignore.exists():
                archive(dest_ignore, root)
            dest_ignore.write_text((old + '\n\n' if old else '') + new + '\n', encoding='utf-8')
        release_ignore.unlink()
    # Replace the main README and consolidate the hardware README.
    for folder in (root, root / 'hardware/ArmMotionIMU'):
        release = folder / 'README.release.md'
        if release.exists():
            archive(folder / 'README.md', root)
            release.rename(folder / 'README.md')
        for path in sorted(folder.glob('README_*.md')):
            archive(path, root)
    if repo:
        path = root / 'README.md'
        text = path.read_text(encoding='utf-8').replace('<OWNER>/ArmMotionLab', repo)
        path.write_text(text, encoding='utf-8')
    # Keep the actual local implementation; change only the outdated documentation link.
    for name in ('arm_motion_lab.py', 'arm_motion_lab_research.py', 'tools/final_launcher.py'):
        path = root / name
        if path.is_file():
            old = path.read_text(encoding='utf-8')
            new = old.replace('README_final.md', 'README.md')
            if new != old:
                path.write_text(new, encoding='utf-8')
    path = root / 'requirements.txt'
    if not path.exists() or path.read_text(encoding='utf-8') != requirements:
        archive(path, root)
        path.write_text(requirements, encoding='utf-8')
    archive(root / 'requirements-mujoco.txt', root)
    # Archive known launcher backups; research launcher remains in place.
    for path in sorted(root.glob('arm_motion_lab.py*.bak')):
        archive(path, root)
    print('\nГотово. Исходники и измерения сохранены. Старые инструкции в .local_archive/.')
    print('Основные версии:\n' + requirements)
    print('Проверь git status и git diff --cached --stat перед публикацией.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', help='GitHub OWNER/ArmMotionLab для ссылок в README')
    args = p.parse_args()
    prepare(ROOT, args.repo)


if __name__ == '__main__':
    main()
