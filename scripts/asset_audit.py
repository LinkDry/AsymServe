"""Offline checks for the pre-move archive. Never used by acquisition or freezing.

The original digest is pinned at d425bd2. The second digest identifies the
specific relocation edit in this commit. No substitutions for data or DLLs.
"""
from pathlib import Path

RELOCATION = {
    "scripts/r3/service.py": [
        "bf73745624394282c788e8da31f1932355227022d054615e4f3871f0f01781af",
        "734817a29aaa9b9b94871f7d35407a5328d2a6341e761323bc05a77706b5fde2"
    ],
    "scripts/r36/server.py": [
        "816e40fbda2b293ae3bc25a58af9034d013bc67ba246910bd86cc6b286968a0a",
        "53b713aec905dc68738ed21c9ae738ed161427ca7862bd0ccc4620426a058be8"
    ],
    "scripts/r36/run.py": [
        "4bd788189913056ac109c0ba9eb04bb5e723b5363dd699bc64ef7fa16a628d52",
        "e0d814350b0c4cde2d5fc653a5f25b4fc88bcf8bfac28b1f8f5a728af861983e"
    ],
    "scripts/r2/assets.py": [
        "1cdd9d9aa3be7ef742453568a4433168f727bc9aca7c7bbf2da35df2f177e6e4",
        "077ebaad84c92d70bbdf18dd9b2c49e38fecc782c4d3ba2252175e8b53e983f2"
    ],
    "scripts/r37/runtime.py": [
        "e387933b07b1d1cbaa80cefa3c2596a537c36e9c906320a49564271fdcd42b5d",
        "c59309a694002055cdeb2d099a22f47a304c3aab6be6d256ba9092c6d3aca217"
    ],
    "scripts/r37/run.py": [
        "7389b408bb68cb67d1ee1027c64b90f181eafeac5c55dadf72f3c990d1fb3b31",
        "f52fd3ef95f578af9ded0b746b502950288ce214d64b8fe203a68c4ebf620a05"
    ],
    "scripts/r4/plan.py": [
        "8876630bc8ecb6bd79fa16728f34e82d90935cebd4075255b089e204fb4aae79",
        "be78fe79e3f8754f29afc2dd5985525b9a229b2a55f995b579a1149bf24cee9d"
    ],
    "scripts/r4/build.ps1": [
        "e0bec9a276e3e50485eda8dc38fc09a493da1087958e98b2ee5503b70455516d",
        "14ca9cdebd722716f77572001dc148b6eb769455bf47e50b7add5ef6b0a02e02"
    ]
}

def check_archive_hash(path, actual, expected):
    if actual == expected:
        return
    key = Path(path).as_posix()
    if RELOCATION.get(key) != [expected, actual]:
        raise ValueError(f"Archive checksum mismatch: {key}")
