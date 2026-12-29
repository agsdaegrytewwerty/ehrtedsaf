"""Extract the pinned libjxl tools and verify lossless RGB8 round trips without network access."""
import hashlib
import io
import lzma
from pathlib import Path
import subprocess
import tarfile

OUT = Path("/verified")
TOOLS = {
    "cjxl": "40ae9b84d12c29e69aea66f8a3899bb5dc7c3d766a0e6c385239f0bc4b83408c",
    "djxl": "4e5b44ce62f2c8ee664c89874f00105f17222b3a6af6dd88b88ce5dc2d53c7c4",
}


def install():
    blob = Path("/tmp/jxl.tar.lz").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == "637599dae477dbb4e6d6ee71b0554e8a65c20dc25fd2892cf2bebb935d54d527"
    # This archive's first lzip member contains all licenses and tools.
    decoder = lzma.LZMADecompressor(
        format=lzma.FORMAT_RAW, filters=[dict(id=lzma.FILTER_LZMA1, dict_size=1 << 25)])
    data = decoder.decompress(blob[6:], max_length=36 << 20)
    assert decoder.eof
    OUT.mkdir(mode=0o755)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for member in archive:
            name = member.name
            if not member.isfile():
                continue
            if name.startswith("LICENSE.") and "/" not in name:
                (OUT / name).write_bytes(archive.extractfile(member).read())
            elif name in ("tools/cjxl", "tools/djxl"):
                tool = OUT / Path(name).name
                content = archive.extractfile(member).read()
                assert hashlib.sha256(content).hexdigest() == TOOLS[tool.name]
                tool.write_bytes(content)
                tool.chmod(0o755)
    assert (OUT / "LICENSE.jpeg-xl").is_file()


def run(tool, data, *options):
    return subprocess.run([OUT / tool, "-", "-", *options, "--num_threads=2", "--quiet"],
                          input=data, check=True, capture_output=True, timeout=60).stdout


def verify():
    for width, height in [(33, 65), (1152, 1536), (1344, 1792)]:
        ppm = f"P6\n{width} {height}\n255\n".encode() + hashlib.shake_256(b"pixel-test").digest(width * height * 3)
        raw = run("cjxl", ppm, "-d", "0", "-e", "3", "-g", "0", "--container=0")
        assert raw.startswith(b"\xff\x0a")
        assert run("djxl", raw, "--output_format=ppm") == ppm
        print("Verified offline RGB8 round trip", width, height)


if __name__ == "__main__":
    install()
    verify()
