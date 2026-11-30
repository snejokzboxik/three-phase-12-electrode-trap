"""Continue the interrupted manuscript from curated, cached literature.

Avoid repeating the 36 discovery queries. The fresh writing-stage budget is
three model processes; all previous run counters are retained unchanged.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,sys

ROOT=Path(__file__).resolve().parents[1];PACKAGE=ROOT/'paper_orchestra'
VENDOR=PACKAGE/'.runtime/paper-orchestra';SOURCE=PACKAGE/'drafts/manuscript_20261129_04'
DEST=PACKAGE/'manuscript';CALLS=PACKAGE/'.runtime/manuscript_continuation_calls'
sys.path.insert(0,str(PACKAGE/'adapters'));sys.path.insert(0,str(VENDOR))

SELECTED={
 'Wester2009':('10.1088/0953-4075/42/15/154001','Review of multipole effective potentials and their assumptions; cooling requires additional physics.'),
 'Hasegawa2005':('10.1103/physreva.72.043403','Rotating quadrupole RF confinement is established prior work; distinguish its leading order from the present octupole-leading field.'),
 'Park2026':('10.1103/sxc6-199m','Published 5 November 2026. Experimental rotating quadrupole confinement in an eight-rod apparatus and loss reduction at matched central confinement are prior results. Do not claim either as new here.'),
 'Boerboom1995':('10.1016/0168-1176(95)04218-a','The institutional repository abstract explicitly describes twelve standard rod-voltage distributions in a dodecapole constellation and their multipole expansions. Voltage-pattern-dependent fields in twelve rods are established prior work. Only this abstract-level scope was checked.'),
 'Konenkov2010':('10.1016/j.ijms.2009.10.007','Publisher text discusses spatial harmonics of round-electrode multipoles. Do not claim first identification of electrode-shape harmonics or assume our rods are optimized.'),
 'Rugar1991':('10.1103/physrevlett.67.699','A general classical parametric-excitation context, not an ion-trap cooling benchmark or evidence for our pulse parameters.'),
 'Kruskal1962':('10.1063/1.1724285','General asymptotic and adiabatic-invariant context. Derive the radial action scaling for the stated power-law potential and specify its assumptions.'),
}

def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def latex(value):
    value=str(value)
    for a,b in (('&',r'\&'),('%',r'\%'),('_',r'\_')):value=value.replace(a,b)
    return value

def prepare():
    if (DEST/'preparation.json').is_file():return
    DEST.mkdir(parents=True,exist_ok=True)
    shutil.copytree(PACKAGE/'trap_materials/figures',DEST/'figures',dirs_exist_ok=True)
    shutil.copytree(PACKAGE/'trap_materials/supporting_data',DEST/'supporting_data',dirs_exist_ok=True)
    for name in ('idea_sparse.md','experimental_log.md','claim_ledger.json'):
        shutil.copyfile(PACKAGE/'trap_materials'/name,DEST/name)
    outline=json.loads((SOURCE/'outline.json').read_text(encoding='utf-8'))
    dump(DEST/'outline.json',outline)
    bib=(PACKAGE/'trap_materials/verified_references.bib').read_text(encoding='utf-8')
    library={
      'Paul1990':dict(title='Electromagnetic traps for charged and neutral particles',authors=['Wolfgang Paul'],year=1990,abstract='',scope_note='RF-trapping background; do not transfer quadrupole stability boundaries to our higher multipoles.'),
      'Rahav2003':dict(title='Effective Hamiltonians for periodically driven systems',authors=['Saar Rahav','Ido Gilary','Shmuel Fishman'],year=2003,abstract='',scope_note='High-frequency averaging, slow/fast coordinate separation and higher-order terms are established theory.'),
      'KirillovLevi2017':dict(title='A Coriolis force in an inertial frame',authors=['Oleg Kirillov','Mark Levi'],year=2017,abstract='',scope_note='An inertial-frame Coriolis-like force for a rotating saddle is prior work.'),
      'CoxLevi2017':dict(title='The ponderomotive Lorentz force',authors=['Graham Cox','Mark Levi'],year=2017,abstract='',scope_note='The general magnetic-like term from rapidly periodic potentials is prior work; arXiv:1707.04970, revised 2020. Our slowly varying-parameter truncation is not their full theorem.'),
    }
    records={}
    for path in sorted((SOURCE/'codex_calls/metadata').glob('*.json')):
        record=json.loads(path.read_text(encoding='utf-8'));item=record.get('result')
        if item and item.get('doi'):records[item['doi'].lower()]=(item,path)
    provenance={}
    for key,(doi,note) in SELECTED.items():
        item,path=records[doi];journal=item.get('journal') or {}
        fields=dict(title=item['title'],author=' and '.join(a['name'] for a in item['authors']),
                    journal=journal.get('name') or item.get('venue'),year=item['year'],
                    volume=journal.get('volume'),
                    pages=journal.get('pages') or {'Hasegawa2005':'043403','Park2026':'L050801'}.get(key),doi=item['doi'])
        bib+='\n@article{'+key+',\n'+',\n'.join('  '+k+'={'+latex(v)+'}' for k,v in fields.items() if v)+'\n}\n'
        library[key]=dict(title=item['title'],authors=[a['name'] for a in item['authors']],year=item['year'],
                          abstract=item.get('abstract') or '',scope_note=note,doi=doi,metadata_source=item['metadata_source'])
        provenance[key]=dict(metadata_record=str(path.relative_to(ROOT)),sha256=sha(path),doi=doi)
    bib+='''
@book{Hairer1993,
 author={Hairer, Ernst and N{\\o}rsett, Syvert P. and Wanner, Gerhard},
 title={Solving Ordinary Differential Equations I: Nonstiff Problems},
 edition={2}, publisher={Springer}, year={1993}
}
@article{Owen1997,
 author={Owen, Art B.}, title={Monte Carlo Variance of Scrambled Net Quadrature},
 journal={SIAM Journal on Numerical Analysis}, volume={34}, pages={1884--1910},
 year={1997}, doi={10.1137/S0036142994277468}
}
'''
    library['Hairer1993']=dict(title='Solving Ordinary Differential Equations I: Nonstiff Problems',authors=['Ernst Hairer','Syvert P. Norsett','Gerhard Wanner'],year=1993,abstract='',scope_note='DOP853 algorithm reference; official author software page specifies order 8(5,3) and seventh-order dense output: https://unige.ch/~hairer/software .')
    library['Owen1997']=dict(title='Monte Carlo Variance of Scrambled Net Quadrature',authors=['Art B. Owen'],year=1997,abstract='',scope_note='Scrambled-net integration background; do not replace replicate-level uncertainty by independent-point binomial intervals. Publisher metadata and abstract checked: https://doi.org/10.1137/S0036142994277468 .')
    (DEST/'references.bib').write_text(bib,encoding='utf-8');dump(DEST/'citation_map.json',library)
    shutil.copyfile(PACKAGE/'templates/pre/template.tex',DEST/'template.tex')
    guide=(PACKAGE/'templates/pre/guidelines.md').read_text(encoding='utf-8')
    guide=guide.replace('PaperOrchestra has not yet been run for this package.','PaperOrchestra and Codex CLI have now been used for outlining, literature discovery and drafting. The final authors must verify the disclosure before submission.')
    guide+='\n\n## Continuation instructions, 2026-11-30\n\n'
    guide+='The literature discovery stage was interrupted by the Codex account limit. Use only the curated citation keys below; do not invent missing citation candidates from the outline. The outline is a planning aid, while the simulation log fixes all numbers. Write all sections, including the introduction, into the supplied empty template. Aim for approximately 6000 main-text words with useful appendices; preserve all eight prepared main figures. No new web search or simulations are needed for this drafting call.\n\n'
    guide+='Make the novelty modest and specific: known field synthesis and known ponderomotive magnetic forces are context. The contribution tested here is normalization-dependent finite-time retention, higher-mode ablations, compensated-drive response, and a quantitative demonstration of the limits of a truncated effective model. Do not claim priority for a twelve-electrode multipole or a rotating RF trap. Distinguish our transverse single-particle model from experimental quadrupole traps.\n\n'
    guide+='Common AM scales the leading frozen potential, without independently changing its normalized shape. Preserve the 4/17 primary angular successes and label the 17/17 paired diagnostic secondary. Do not claim ensemble cooling, infinite stability or chirp-enhanced ensemble capture. Do not include fake author information, an unverified public data deposition, or claims of author approval. The accompanying package contains selected tables and inputs; large RF arrays remain local.\n\n'
    guide+='The following are editorial source-scope notes, not abstracts or full-text reproductions:\n\n'
    guide+='\n\n'.join(key+': '+item['scope_note'] for key,item in library.items())
    (DEST/'guidelines.md').write_text(guide+'\n',encoding='utf-8')
    dump(DEST/'preparation.json',dict(date='2026-11-30',source_run=str(SOURCE.relative_to(ROOT)),
        previous_call_state=json.loads((SOURCE/'codex_calls/state.json').read_text()),
        source_metadata=provenance,references=len(library),seed_bibliography_sha256=sha(PACKAGE/'trap_materials/verified_references.bib'),
        drafting_call_budget=3,notes='Curated continuation, not a completed stock end-to-end PaperOrchestra pipeline'))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--write',action='store_true');parser.add_argument('--compile',action='store_true');args=parser.parse_args()
    prepare()
    if args.write:
        if (DEST/'manuscript.tex').is_file():raise RuntimeError('A manuscript already exists; preserve and review it rather than overwrite it')
        from codex_backend import install
        cfg=json.loads((PACKAGE/'runtime_config.json').read_text(encoding='utf-8'))
        settings=dict(cfg['codex'],max_calls=3,max_concurrent_calls=1)
        backend=install(CALLS,settings)
        from methods.agents.section_writing_agent import SectionWritingAgent
        agent=SectionWritingAgent(str(DEST/'outline.json'),str(DEST/'template.tex'),str(DEST/'idea_sparse.md'),
            str(DEST/'experimental_log.md'),str(DEST/'citation_map.json'),str(DEST/'figures/info.json'),str(DEST/'guidelines.md'),model_name='codex')
        agent.run(str(DEST/'manuscript.tex'))
        dump(DEST/'writing_status.json',dict(passed=True,stage='PaperOrchestra SectionWritingAgent',
            calls=backend.state,adapter_sha256=sha(PACKAGE/'adapters/codex_backend.py'),source_sha256=sha(DEST/'manuscript.tex')))
    if args.compile:
        from utils.pdf_utils import compile_latex
        compile_latex(str(DEST),str(DEST/'manuscript.pdf'),'manuscript',timeout=90)
        if not (DEST/'manuscript.pdf').is_file():raise RuntimeError('Manuscript PDF compilation failed')
    print('Manuscript continuation directory:',DEST,flush=True)

if __name__=='__main__':main()
