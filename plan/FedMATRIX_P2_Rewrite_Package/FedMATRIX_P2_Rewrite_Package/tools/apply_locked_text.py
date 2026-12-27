#!/usr/bin/env python3
"""Apply fixed prose/figure replacements to the inspected manuscript only.
No training, optimizer edits, git writes, or automatic paraphrasing.
"""
from __future__ import annotations
import argparse
import difflib
import hashlib
import shutil
from pathlib import Path

BLOB='e86de20b821c9316c7c5448445c95d65cf51fb92'
STAMP='% FM_P2_FINAL_REWRITE_V4'

def git_blob(data: bytes) -> str:
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()

def replace_body(text: str, start: str, end: str, body: str) -> str:
    if text.count(start)!=1 or text.count(end)!=1:
        raise ValueError('Ambiguous/missing anchor: '+start+' -> '+end)
    a=text.index(start)+len(start);b=text.index(end,a)
    return text[:a]+'\n'+body.strip()+'\n\n'+text[b:]

def span(text: str, start: str, end: str) -> str:
    a=text.index(start);b=text.index(end,a)
    return text[a:b]

def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    a=p.parse_args();root=a.repo.resolve()
    package=Path(__file__).resolve().parents[1]
    paper=root/'paper_assets/04_manuscript';target=paper/'main.tex'
    data=target.read_bytes();original=data.decode('utf-8')
    if STAMP in original:
        print('Fixed rewrite stamp already present. No text overwritten.');return
    if git_blob(data)!=BLOB:
        raise SystemExit('Manuscript differs from the inspected blob. Do not reset it. Report the changed blocks and apply only independently verified anchors from the plan.')
    def payload(name): return (package/'payload'/name).read_text(encoding='utf-8')
    # All edits are computed in memory. Disk writes occur only after checks.
    text=replace_body(original,r'\begin{abstract}',r'\end{abstract}',payload('abstract.tex'))
    text=replace_body(text,r'\section{Introduction}',r'\section{Related Work}\label{Sec.relatedworks}',payload('introduction.tex'))
    text=replace_body(text,r'\section{Related Work}\label{Sec.relatedworks}',r'\section{System Model and Problem Formulation}\label{sec.model}',payload('related_work.tex'))
    text=replace_body(text,r'\subsection{Framework Overview}',r'\subsection{Client-Conditioned Matrix Profiling}\label{sec:fm-profiling}',payload('overview_section.tex'))
    text=replace_body(text,r'\subsection{Client-Conditioned Matrix Profiling}\label{sec:fm-profiling}',r'\subsection{Resource-Feasible Matrix Allocation}\label{sec:fm-allocation}',payload('profiling.tex'))
    start=r'\subsection{Scoring Reliability}\label{sec:fm-score-study}'
    end='\\FloatBarrier\n\\section{Conclusion}\\label{Sec.conclusion}'
    if text.count(start)!=1 or text.count(end)!=1: raise ValueError('Experiment anchors mismatch')
    aa=text.index(start);bb=text.index(end,aa)
    text=text[:aa]+payload('controlled_experiments.tex').strip()+'\n\n'+text[bb:]
    text=replace_body(text,r'\section{Conclusion}\label{Sec.conclusion}',r'\appendices',payload('conclusion.tex'))
    anchor='\\clearpage\n\\begin{thebibliography}{99}'
    if text.count(anchor)!=1: raise ValueError('Appendix insertion point mismatch')
    text=text.replace(anchor,payload('appendix_controls.tex').strip()+'\n\n'+anchor)
    # Replace only the opening evaluation sentence; existing main results stay intact.
    old='In this section, we evaluate the effectiveness of the proposed \\method{} through extensive simulations across diverse datasets and model settings.'
    new=('We evaluate the complete framework on the main benchmark settings and use controlled studies to distinguish selection granularity, scoring reliability, and component effects. Resource-efficiency comparisons use the stated analytical client profiles.')
    if text.count(old)!=1: raise ValueError('Evaluation opening anchor mismatch')
    text=text.replace(old,new)
    theory=r'\subsection{Convergence of Matrix-Wise Aggregation}'
    experiments=r'\section{Experiments}\label{Sec.evaluation}'
    if span(original,theory,experiments)!=span(text,theory,experiments):
        raise ValueError('Convergence subsection was unexpectedly modified')
    allocation=r'\subsection{Resource-Feasible Matrix Allocation}\label{sec:fm-allocation}'
    if span(original,allocation,theory)!=span(text,allocation,theory):
        raise ValueError('Allocation/training/algorithm content unexpectedly changed')
    sys=r'\section{System Model and Problem Formulation}\label{sec.model}'
    design=r'\section{FedMATRIX-LoRA Design}\label{Sec.alg}'
    if span(original,sys,design)!=span(text,sys,design):
        raise ValueError('System model unexpectedly modified')
    proofs=r'\section{Proofs for Matrix-Wise Aggregation}'
    originalproof=span(original,proofs,anchor).strip()
    newproof=span(text,proofs,r'\section{Complete Controlled-Study Results}').strip()
    if originalproof!=newproof: raise ValueError('Existing appendix proof unexpectedly modified')
    for label in ['eq:fim','eq:depth','eq:normalization','fig:fm-motivation','fig:overview',
                  'sec:fm-score-study','sec:fm-ablations','app:fm-convergence']:
        if text.count('\\label{'+label+'}')!=1: raise ValueError('Duplicate/missing label: '+label)
    if r'\begin{picture}' in text: raise ValueError('Legacy overlay figure was not fully removed')
    text=STAMP+'\n'+text
    f1=root/'paper_assets/05_figures/experiment_p2_20261027/experiment_P2.pdf'
    f2=package/'figures/fig2_method_overview_p2.pdf'
    if not f1.is_file() or not f2.is_file(): raise FileNotFoundError('Missing prescribed PDF figure')
    for name in ['fm_a_verified_table.tex','fm_p2_complete_table.tex','fm_p_corrected_table.tex']:
        if not (paper/'generated'/name).is_file():
            raise FileNotFoundError('Run prepare_paper_evidence.py first: '+name)
    backup=paper/'.rewrite_backups'/('main_before_p2_'+BLOB[:12]+'.tex')
    backup.parent.mkdir(parents=True,exist_ok=True)
    if not backup.exists(): backup.write_bytes(data)
    shutil.copyfile(f1,paper/'figures/fig1_p2_granularity.pdf')
    shutil.copyfile(f2,paper/'figures/fig2_method_overview_p2.pdf')
    shutil.copyfile(package/'figures/fig2_method_overview_p2.tex',paper/'figures/fig2_method_overview_p2.tex')
    diff=''.join(difflib.unified_diff(original.splitlines(keepends=True),text.splitlines(keepends=True),
                                    fromfile='main.tex (inspected)',tofile='main.tex (P2 rewrite)'))
    (paper/'generated/p2_rewrite.diff').write_text(diff,encoding='utf-8')
    target.write_text(text,encoding='utf-8')
    readme=paper/'README.md'
    note='Status: the English P2 rewrite is applied; the Chinese reading version has not been synchronized by this patch.'
    if readme.exists():
        oldreadme=readme.read_text(encoding='utf-8')
        if note not in oldreadme: readme.write_text(oldreadme.rstrip()+'\n\n'+note+'\n',encoding='utf-8')
    print('Applied locked prose and figure patch to',target)
    print('Preserved: system model, DP/aggregation/algorithm, convergence theorem and original appendix proof.')
    print('Not edited: training code, raw data, historical result plots, Chinese manuscript.')

if __name__=='__main__': main()
