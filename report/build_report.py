import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from docx_helpers import new_doc
from part1 import part1
from part2 import part2
from part3 import part3
d = new_doc()
part1(d); part2(d); part3(d)
out = os.path.join(os.path.dirname(__file__), "MAT422_Final_Paper.docx")
d.save(out); print("saved", out)
