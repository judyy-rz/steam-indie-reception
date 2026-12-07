import pandas as pd
import numpy as np
import ast, json, csv, re, html, hashlib
from pathlib import Path
import matplotlib.pyplot as plt
from IPython.display import display

path = Path('games.csv')
DOWNLOAD_DATE = "2026-12-04"  # User-reported download date (New York time).
DOWNLOAD_TIME = "10:49 AM EST"
DATASET_VERSION = None  # Fill in the Kaggle version if known.
RELEASE_CUTOFF = pd.Timestamp('2026-12-06')
assert path.exists(), 'Place the original games.csv beside this notebook.'
h = hashlib.sha256()
with path.open('rb') as f:
    for block in iter(lambda: f.read(1024 * 1024), b''):
        h.update(block)
metadata = dict(source='https://www.kaggle.com/datasets/fronkongames/steam-games-dataset', original_filename=path.name,
                download_date=DOWNLOAD_DATE, download_time=DOWNLOAD_TIME, dataset_version=DATASET_VERSION, sha256=h.hexdigest(), release_cutoff=str(RELEASE_CUTOFF.date()))
print(metadata)

with path.open(encoding='utf-8-sig', newline='') as f:
    columns = next(csv.reader(f))
if 'DiscountDLC count' in columns:
    i = columns.index('DiscountDLC count')
    columns[i:i+1] = ['Discount', 'DLC count']
keep = ['AppID','Name','Developers','Price','Release date','Genres','Supported languages','Windows','Mac','Linux','Positive','Negative']
df = pd.read_csv(path, header=0, names=columns, usecols=keep)
log = []
def record(step, before, after):
    log.append({'step':step,'before':before,'after':after,'removed':before-after})
record('Raw records', len(df), len(df))

print(df.shape)
display(df.head())
display(df.isna().sum().to_frame('missing_raw'))

# 2. Check duplicates and IDs.
before = len(df)
df = df.drop_duplicates().copy()
record('Duplicate selected-field records', before, len(df))
before = len(df)
df['AppID'] = pd.to_numeric(df['AppID'], errors='coerce')
df = df[df['AppID'].notna() & (df['AppID'] > 0) & (df['AppID'] % 1 == 0)].copy()
df = df[~df['AppID'].duplicated(keep=False)].copy()
record('Invalid or conflicting AppID', before, len(df))
df['AppID'] = df['AppID'].astype('int64')
# 3. Parse dates and numeric fields, then filter.
df['Release date'] = pd.to_datetime(df['Release date'], format='mixed', errors='coerce')
for col in ['Price','Positive','Negative']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
# Fixed cutoff for reproducibility; release date is a proxy for release status.
before = len(df)
df = df[df['Release date'].notna() & (df['Release date'] <= RELEASE_CUTOFF)].copy()
record('Valid release date by 2026-12-06', before, len(df))
before = len(df)
df = df[df['Genres'].str.contains(r'(?:^|,)\s*Indie\s*(?:,|$)', regex=True, na=False)].copy()
record('Indie genre', before, len(df))
before = len(df)
df = df[np.isfinite(df['Price']) & (df['Price'] > 0)].copy()
record('Positive valid price', before, len(df))
before = len(df)
valid = np.isfinite(df['Positive']) & np.isfinite(df['Negative']) & (df['Positive'] >= 0) & (df['Negative'] >= 0) & (df['Positive'] % 1 == 0) & (df['Negative'] % 1 == 0)
df = df[valid].copy()
record('Valid review counts', before, len(df))
df['total_reviews'] = df['Positive'] + df['Negative']
before = len(df)
df = df[df['total_reviews'] >= 50].copy()
record('At least 50 reviews', before, len(df))

display(pd.DataFrame(log))

def comma_list(value):
    if pd.isna(value):
        return None
    return [x.strip() for x in value.split(',') if x.strip()]

SUFFIX = re.compile(r'(?:LLC\.?|L\.L\.C\.|Inc\.?|Ltd\.?|Co\.?|Corp\.?|GmbH|Limited|LLP|PLC|S\.A\.|s\.r\.o\.?)', re.I)
def developer_list(value):
    parts = comma_list(value)
    if parts is None:
        return None
    names = []
    for part in parts:
        if SUFFIX.fullmatch(part) and names:
            names[-1] += ', ' + part
        else:
            names.append(part)
    return list(dict.fromkeys(names))

def old_language_list(value):
    if pd.isna(value):
        return None
    try:
        items = ast.literal_eval(value)
        if isinstance(items, list) and all(isinstance(x,str) for x in items):
            return list(dict.fromkeys(x.strip() for x in items if x.strip()))
    except (ValueError, SyntaxError):
        pass
    return None

def language_list(value):
    items = old_language_list(value)
    if items is None:
        return None
    cleaned = []
    for item in items:
        item = html.unescape(item)
        item = re.sub(r'<[^>]+>|\[/?(?:b|i|u|url|color|size)(?:=[^\]]*)?\]', ' ', item, flags=re.I)
        item = re.sub(r'\(all with full audio support\)', '', item, flags=re.I)
        item = re.sub(r'\s+', ' ', item).strip(' *')
        if item.casefold() == 'english dutch english':
            cleaned.extend(['English','Dutch'])
        elif item:
            cleaned.extend(x.strip() for x in re.split(r'[,;]', item) if x.strip())
    return list(dict.fromkeys(cleaned)) or None

assert developer_list('Dejobaan Games, LLC,Owlchemy Labs') == ['Dejobaan Games, LLC','Owlchemy Labs']
assert developer_list('TALESSHOP Co., Ltd.') == ['TALESSHOP Co., Ltd.']
assert language_list("['English[b][/b]', 'English Dutch  English']") == ['English','Dutch']
assert language_list("['Japanese (all with full audio support)']") == ['Japanese']
assert language_list('invalid') is None
assert language_list('[]') is None
assert developer_list('CINEMAX,s.r.o.') == ['CINEMAX, s.r.o.']

old_dev = df['Developers'].apply(comma_list)
old_lang = df['Supported languages'].apply(old_language_list)
df['genres'] = df['Genres'].apply(comma_list)
df['developers'] = df['Developers'].apply(developer_list)
df['supported_languages'] = df['Supported languages'].apply(language_list)
df['language_count'] = df['supported_languages'].apply(lambda x: len(x) if x is not None else pd.NA).astype('Int64')
changed_dev = pd.Series([a != b for a,b in zip(old_dev,df['developers'])],index=df.index)
changed_lang = pd.Series([a != b for a,b in zip(old_lang,df['supported_languages'])],index=df.index)
print('Developer lists changed:', changed_dev.sum())
print('Language lists changed:', changed_lang.sum())
print('Missing language counts:', df['language_count'].isna().sum())
print('Empty language lists:', (df['language_count']==0).sum())
print('Remaining standalone company suffixes:', sum(SUFFIX.fullmatch(x) is not None for row in df['developers'].dropna() for x in row))
display(df.loc[changed_dev,['AppID','Developers','developers']].head(8))
display(df.loc[changed_lang,['AppID','Supported languages','supported_languages','language_count']].head(8))
assert df.loc[old_lang.isna(), 'supported_languages'].isna().all()
assert (df['language_count'].dropna() > 0).all()

df['release_year'] = df['Release date'].dt.year
df['positive_rate'] = df['Positive'] / df['total_reviews']
for col in ['Windows','Mac','Linux']:
    df[col] = df[col].astype(str).str.lower().map({'true':1,'false':0,'1':1,'0':0}).astype('Int64')
for col in ['genres','developers','supported_languages']:
    df[col] = df[col].apply(lambda x: json.dumps(x, ensure_ascii=False) if x is not None else None)
df = df.rename(columns={'Name':'name','Price':'price','Release date':'release_date','Windows':'windows','Mac':'mac','Linux':'linux','Positive':'positive','Negative':'negative'})
output = ['AppID','name','developers','price','release_date','release_year','genres','supported_languages','language_count','windows','mac','linux','positive','negative','total_reviews','positive_rate']
df = df[output].sort_values('AppID').reset_index(drop=True)
assert df['AppID'].is_unique
assert df['positive_rate'].between(0,1).all()
assert (df['total_reviews'] >= 50).all()

assert df['price'].gt(0).all()
assert df['release_date'].le(RELEASE_CUTOFF).all()
assert (df['positive'] + df['negative']).eq(df['total_reviews']).all()
assert np.allclose(df['positive'] / df['total_reviews'], df['positive_rate'])
assert df['genres'].map(lambda v: 'Indie' in json.loads(v)).all()
for col in ['windows','mac','linux']:
    assert df[col].dropna().isin([0,1]).all()
assert df['supported_languages'].isna().equals(df['language_count'].isna())
valid_lang = df['supported_languages'].notna()
assert df.loc[valid_lang,'supported_languages'].map(lambda x: len(json.loads(x))).eq(df.loc[valid_lang,'language_count']).all()
print('Final shape:', df.shape)
display(df.isna().sum().to_frame('missing'))
display(df.head())
df.to_csv('cleaned_games_v2.csv', index=False)
pd.DataFrame(log).to_csv('cleaning_log_v2.csv', index=False)
Path('dataset_metadata_v2.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

