"""Rebuild the reviewed September BTS projection from an authorized local ZIP only."""
from argparse import ArgumentParser
from csv import reader, writer
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import os
import re
import stat

from bts_verified_month import CSV_HASH, FILENAME
from bts_workbench import SCHEMA


ARCHIVE_SHA = 'df860a15cf6fa004db86f9449bd17650492b10f0e3854a55acfcb517186f87b0'
ARCHIVE_BYTES = 28_110_802
ARCHIVE_CSV = 'On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2026_9.csv'
AIRPORTS = {'ATL', 'DEN', 'DFW', 'ORD'}
CAP = 384 * 1024 * 1024


def require(condition, description):
    if not condition:
        raise ValueError(description)


def digest(p):
    out = sha256()
    with p.open('rb') as stream:
        for data in iter(lambda: stream.read(128*1024), b''):
            out.update(data)
    return out.hexdigest()


def project(archive, destination):
    archive, destination = Path(archive), Path(destination)
    require(archive.is_file() and not archive.is_symlink() and archive.stat().st_size == ARCHIVE_BYTES,
            'Select the exact reviewed local archive; no fetch or fallback.')
    require(digest(archive) == ARCHIVE_SHA, 'The source archive digest differs.')
    require(not os.path.lexists(destination), 'Projection requires a new isolated output directory.')
    destination.mkdir(exist_ok=False)
    provisional = destination / (FILENAME + '.unverified')
    with ZipFile(archive) as z:
        items = z.infolist()
        require(1 <= len(items) <= 3, 'Unexpected members.')
        for item in items:
            parts = PurePosixPath(item.filename)
            require(len(parts.parts) == 1 and parts.name == item.filename and not item.flag_bits & 1
                    and not stat.S_ISLNK(item.external_attr >> 16) and not item.is_dir()
                    and item.compress_type in (0,8) and item.compress_size <= ARCHIVE_BYTES,
                    'Disallowed archive member.')
        members = [item for item in items if item.filename == ARCHIVE_CSV]
        require(len(members) == 1 and members[0].file_size <= CAP, 'Unexpected CSV member or inflation size.')
        with TextIOWrapper(z.open(members[0]),encoding='utf-8-sig',newline='') as raw, provisional.open('x',encoding='utf-8',newline='') as out:
            lines = reader(raw,strict=True)
            header = next(lines)
            require(all(header.count(f)==1 for f in SCHEMA), 'Unexpected BTS field definition.')
            indexes = tuple(header.index(f) for f in SCHEMA)
            rows = writer(out,lineterminator='\n')
            rows.writerow(SCHEMA)
            n=kept=0
            for row in lines:
                require(len(row)==len(header) and n<850_000, 'Unexpected CSV width or population.')
                n+=1
                select = tuple(row[i] for i in indexes)
                day, _, _, origin, dest, *_ = select
                require(re.fullmatch(r'2026-09-(0[1-9]|[12][0-9]|30)',day), 'Out-of-scope date.')
                if origin in AIRPORTS and dest in AIRPORTS and origin != dest:
                    rows.writerow(select)
                    kept+=1
            out.flush()
            os.fsync(out.fileno())
    require(n==570266 and kept==6798 and digest(provisional)==CSV_HASH,
            'Population, projection counts or bytes differ; unverified file retained and not admitted.')
    final = destination / FILENAME
    provisional.rename(final)
    return final


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--new-projection-dir',required=True,type=Path)
    a = p.parse_args()
    try:
        print(project(a.archive,a.new_projection_dir))
    except (ValueError,OSError) as error:
        p.error(str(error))


if __name__ == '__main__':
    main()
