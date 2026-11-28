"""Build a clean Windows source release and its separately distributed project assets."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from frozen_docs import verify_frozen_docs


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT/'assets/library'
PROGRAM_FILES = (
    'README.md', 'AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md', 'FROZEN_DOCS.lock.json',
    'FROZEN_TECH_PATH.md', 'FROZEN_TECH_PATH.lock.json', 'THIRD_PARTY_NOTICES.md',
    'docs/手动重新冻结.txt', '新对话启动语.txt', 'licenses/Qwen-Image-2.1-LICENSE.txt',
    '.local/psdkit/psd_builder.py', '.local/psdkit/selftest.py',
    'config/runtime-sources.json', 'config/requirements-client.txt', 'config/dsh_native_front_prompt.txt',
    'config/model-locks/qwen21.json', 'config/model-locks/seethrough.json', 'config/model-locks/vision.json',
    'assets/library/INDEX.json', 'assets/library/config/select_asset.py', 'assets/library/CURRENT_MOUTH_RIG.json',
    'scripts/start-local-services.ps1', 'deploy/huggingface/README.md',
    'deploy/huggingface/ZEROGPU.md', 'deploy/huggingface/qwen-zerogpu/README.md',
    'deploy/huggingface/qwen-zerogpu/requirements.txt', 'deploy/huggingface/qwen-zerogpu/demo.py',
    'deploy/huggingface/seethrough-zerogpu/README.md', 'deploy/huggingface/seethrough-zerogpu/requirements.txt',
    'deploy/huggingface/seethrough-zerogpu/demo.py',
    'deploy/huggingface/qwen/README.md', 'deploy/huggingface/qwen/Dockerfile', 'deploy/huggingface/qwen/weights.sha256',
    'deploy/huggingface/seethrough/README.md', 'deploy/huggingface/seethrough/Dockerfile',
    'deploy/huggingface/seethrough/requirements.txt', 'deploy/huggingface/seethrough/app.py',
)
TOOL_TYPES = {'.py', '.ps1', '.cjs', '.html'}
ASSET_TYPES = {'.png', '.svg', '.json', '.md', '.psd', '.cmo3', '.moc3'}


def program_files():
    files = [ROOT/name for name in PROGRAM_FILES]
    files.extend(p for p in (ROOT/'tools').iterdir() if p.is_file() and p.suffix in TOOL_TYPES)
    return files


def asset_files():
    index = json.loads((LIBRARY/'INDEX.json').read_text(encoding='utf-8'))
    files = [LIBRARY/'README.md']
    for asset in index['assets']:
        folder = (LIBRARY/asset['path']).resolve()
        if not folder.is_relative_to(LIBRARY) or folder == LIBRARY or not folder.is_dir():
            raise ValueError('Missing indexed asset directory: ' + asset['path'])
        members = [p for p in folder.rglob('*') if p.is_file()]
        if not members or any(p.suffix.lower() not in ASSET_TYPES for p in members):
            raise ValueError('Unexpected contents in indexed asset directory: ' + asset['path'])
        files.extend(members)
    return files


def verify_zip(path):
    """Read every payload back through ZIP CRC and compare its separate SHA-256 manifest."""
    with ZipFile(path) as archive:
        names = [i.filename for i in archive.infolist() if not i.is_dir()]
        if not names or len({n.casefold() for n in names}) != len(names):
            raise ValueError('Empty ZIP or duplicate file names')
        for name in names:
            part = PurePosixPath(name)
            if part.is_absolute() or '..' in part.parts or '\\' in name or ':' in name:
                raise ValueError('Invalid release path: ' + name)
        manifests = [n for n in names if PurePosixPath(n).name in ('SHA256SUMS-program.txt', 'SHA256SUMS-assets.txt')]
        if len(manifests) != 1:
            raise ValueError('Expected exactly one package manifest')
        manifest = manifests[0]
        prefix = str(PurePosixPath(manifest).parent) + '/'
        expected = {}
        for line in archive.read(manifest).decode('utf-8').splitlines():
            sha, name = line.split('  ', 1)
            key = prefix + name
            if key in expected:
                raise ValueError('Duplicate checksum: ' + name)
            expected[key] = sha
        if set(expected) != set(names) - {manifest}:
            raise ValueError('ZIP entries differ from the manifest')
        for name, sha in expected.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != sha:
                    raise ValueError('File checksum mismatch: ' + name)
        return len(expected)


def write_zip(path, prefix, stamp, files, kind):
    def entry(name):
        info = ZipInfo(prefix + '/' + name, stamp)
        info.create_system = 3
        info.external_attr = (0o40755 << 16 | 0x10) if name.endswith('/') else (0o100644 << 16)
        info.compress_type = ZIP_DEFLATED
        return info

    hashes = []
    with ZipFile(path, 'x') as archive:
        if kind == 'program':
            for directory in ('input/', 'workspace/', 'output/'):
                archive.writestr(entry(directory), b'')
        for source in sorted(files, key=lambda p: p.relative_to(ROOT).as_posix()):
            if source.resolve() != source or not source.is_file():
                raise ValueError('Missing file or external link: ' + str(source))
            name = source.relative_to(ROOT).as_posix()
            digest = hashlib.sha256()
            with source.open('rb') as src, archive.open(entry(name), 'w') as dst:
                while chunk := src.read(1024*1024):
                    dst.write(chunk)
                    digest.update(chunk)
            hashes.append(digest.hexdigest() + '  ' + name + '\n')
        archive.writestr(entry('SHA256SUMS-' + kind + '.txt'), ''.join(hashes).encode('utf-8'))
    count = verify_zip(path)
    print(f'{path.name}: {count} verified files, {path.stat().st_size} bytes')


def build(output, version):
    frozen = verify_frozen_docs(ROOT)
    day = datetime.strptime(version, '%Y.%m.%d')
    version = day.strftime('%Y.%m.%d')
    release = output.resolve()/version
    if release.exists():
        raise FileExistsError('Choose an unused release directory: ' + str(release))
    release.parent.mkdir(parents=True, exist_ok=True)
    prefix = 'live2d-generator-' + version
    with tempfile.TemporaryDirectory(dir=release.parent) as temp:
        built = Path(temp)/'release'
        built.mkdir()
        archives = [(prefix+'-windows-x64.zip', 'program', program_files()),
                    (prefix+'-project-assets.zip', 'assets', asset_files())]
        sums = []
        for filename, kind, files in archives:
            path = built/filename
            write_zip(path, prefix, day.timetuple()[:6], files, kind)
            with path.open('rb') as stream:
                sums.append(hashlib.file_digest(stream, 'sha256').hexdigest() + '  ' + filename + '\n')
        (built/'SHA256SUMS.txt').write_bytes(''.join(sums).encode('ascii'))
        if verify_frozen_docs(ROOT) != frozen:
            raise ValueError('Frozen documents changed while packaging')
        built.rename(release)
    print(release)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--version', metavar='YYYY.MM.DD')
    action.add_argument('--verify', type=Path, metavar='ARCHIVE.zip')
    parser.add_argument('--output', type=Path, default=ROOT/'dist', help='Parent of the version directory')
    args = parser.parse_args()
    if args.verify:
        print(f'{verify_zip(args.verify)} files verified')
    else:
        build(args.output, args.version)
