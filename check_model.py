from pathlib import Path
import os, sys
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0,str(root/"src"))
from pipeline import KnnSimilar, hours_to_size
import numpy as np
from streamlit.testing.v1 import AppTest
X=np.ones((12,3))
m=KnnSimilar(7).fit(X,np.arange(12))
d,i=m.neighbors(X,exclude_self=True)
assert i.shape==(12,7) and not (i==np.arange(12)[:,None]).any()
assert list(hours_to_size([15.9,16,40,80,160,320]))==["XS","S","M","L","XL","extreme L"]
a=AppTest.from_file(str(root/"app.py"),default_timeout=120).run()
assert not a.exception, a.exception
assert a.button[0].disabled
a.text_input[0].set_value("Интеграция сайта и 1С по возвратам")
for field in a.multiselect:
    if not field.value: field.select(field.options[0])
a.run()
assert not a.button[0].disabled
a.button[0].click().run()
assert not a.exception and len(a.metric)>=3, a.exception
print([x.value for x in a.metric])
