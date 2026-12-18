"""Download official ISOT dataset; extract only the two expected CSV files."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import shutil

URL = 'https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip'
DATA = Path(__file__).resolve().parent / 'data'

def main():
    DATA.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        archive = Path(tmp) / 'isot.zip'
        print('Downloading official ISOT data...')
        urlretrieve(URL, archive)
        with ZipFile(archive) as z:
            members = {Path(name).name.lower(): name for name in z.namelist() if not name.endswith('/')}
            for target in ('Fake.csv', 'True.csv'):
                if target.lower() not in members:
                    raise ValueError(f'{target} not found in archive')
            for target in ('Fake.csv', 'True.csv'):
                with z.open(members[target.lower()]) as source, (DATA / target).open('wb') as dest:
                    shutil.copyfileobj(source, dest)
    print('Done. Run all notebook cells to generate ISOT results.')

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        raise SystemExit(f'Download failed: {exc}\nDownload manually from https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/ and extract Fake.csv and True.csv into data/.')
