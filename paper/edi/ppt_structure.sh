#!/bin/bash
# Build the slide skeleton from the EDI template: duplicate the Overview frame for content slides and the
# literature-table slide for a third table, in the Overview's section order. Usage: ppt_structure.sh template.pptx out.pptx
set -e
SK=/home/saharsh/.claude/skills/synced/2aed9540-0336-45f7-a465-5b4a22af8e75_644037e8-d800-4f00-aeb2-b7ecb8482342/pptx
PY=${PY:-/tmp/claude-1000/s/308795280093/scratchpad/docxvenv/bin/python}
T=$(mktemp -d); python3 -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$1" $T/u
# content slides: Intro, Motivation, Gap, Objective, Architecture, TechStack, Results x3, References, Conclusion = 11
for i in $(seq 1 11); do $PY $SK/scripts/add_slide.py $T/u slide2.xml >/dev/null; done   # slide5..slide15
$PY $SK/scripts/add_slide.py $T/u slide4.xml >/dev/null                                    # slide16 (3rd lit table)
# order: title, overview, intro, motivation, lit x3, gap, objective, arch, tech, results x3, references, conclusion
$PY - "$T/u" <<'PYEOF'
import sys, re
u = sys.argv[1]
rels = open(f'{u}/ppt/_rels/presentation.xml.rels').read()
rid = {m.group(2): m.group(1) for m in re.finditer(r'Id="(rId\d+)"[^>]*Target="slides/(slide\d+\.xml)"', rels)}
rid.update({m.group(1): m.group(2) for m in re.finditer(r'Target="slides/(slide\d+\.xml)"[^>]*Id="(rId\d+)"', rels)})
order = [1, 2, 5, 6, 3, 4, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15]
p = open(f'{u}/ppt/presentation.xml').read()
lst = re.search(r'<p:sldIdLst>(.*?)</p:sldIdLst>', p, re.S).group(1)
ids = {re.search(r'r:id="(rId\d+)"', e).group(1): e for e in re.findall(r'<p:sldId [^>]*/>', lst)}
new = ''.join(ids[rid[f'slide{n}.xml']] for n in order)
assert len(new) and len(order) == len(ids), (len(order), len(ids))
open(f'{u}/ppt/presentation.xml', 'w').write(p.replace(lst, new))
PYEOF
(cd $T/u && rm -f "$2" && zip -qXrDy "$2" .)
rm -rf $T
