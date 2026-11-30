"""Apply documented scientific and typesetting edits to the generated draft."""
from pathlib import Path
import hashlib,json,re,shutil
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'paper_orchestra/manuscript'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    path=P/'manuscript.tex';text=path.read_text(encoding='utf-8');before=sha(path)
    if '% Editorial review revision 1' in text:raise SystemExit('Editorial revision already applied')
    changes=[]
    def replace(old,new):
        nonlocal text
        count=text.count(old)
        if not count:raise ValueError('Expected text missing: '+old[:100])
        text=text.replace(old,new);changes.append(dict(old=old,new=new,occurrences=count))
    replace('The abstract-level account of Boerboom describes','Boerboom describes')
    replace('the supplied power-law potentials','the power-law potentials')
    replace('the supplied RF-trapping and averaging context','the standard RF-trapping and averaging literature')
    replace('nominal h50 and h35 meshes',r'meshes with nominal sizing parameters \(h=50\,\mu\mathrm m\) and \(35\,\mu\mathrm m\), respectively (h50 and h35)')
    replace(r'''    U_j^{S}(t)=U(t)w_j\sin\chi(t),
    \qquad
    (w_0,w_1,w_2)=(1,-1/2,-1/2),''',r'''    U_j^{S}(t)=U(t)w_j\sin\chi(t),''')
    replace('with weights repeated four times. D instead uses',r'where \((w_0,w_1,w_2)=(1,-1/2,-1/2)\) is repeated four times. D instead uses')
    replace('The available source context does not justify identifying this selected truncation with the full scope of a cited theorem.',
            'This selected truncation is not identified with the complete expansions of the cited high-frequency theories.')
    replace(r'Exact primary-tolerance and filtering specifications not reproduced in the supplied record are identified as reproducibility requirements in Appendix~\ref{app:matching}.',
            r'The filter, extraction windows, and primary and secondary decision rules are specified in Appendix~\ref{app:matching}.')
    replace('The supplied record does not reproduce every filter kernel, extraction-window length, or numerical formula for the primary absolute angular tolerance. These are required reproducibility details; no unspecified values are inferred here. Reported success counts and selected sensitivities refer to the recorded criteria. They should be accompanied by the complete measurement implementation in any full reproducibility release.',
            r'''Slow-state extraction uses a local seven-column weighted least-squares fit at centers spaced by 32 dense samples. The angular and AM analyses record 32 samples per initial RF period. Window boundaries follow the integrated RF phase: the nominal half-width is one carrier cycle, and a two-cycle half-width supplies the sensitivity check. Thus the full windows contain two and four phase cycles. With \(u=(t-t_c)/\sigma\), \(\sigma=(t_{\rm last}-t_{\rm first})/(2w)\), the regressors are \(1,u,u^2\) together with \(\cos\Delta\chi,\sin\Delta\chi,u\cos\Delta\chi,u\sin\Delta\chi\). Trapezoidal time weights handle unequal endpoint spacing. The constant and linear coefficients give slow position and velocity; for central cosine/sine vector coefficients \(\bm C,\bm D\), the fitted displacement is
\begin{equation}
 \xi_{\rm rms}=\sqrt{(|\bm C|^2+|\bm D|^2)/2}.
\end{equation}
No endpoint extrapolation is used. Fits require full rank and condition number at most \(10^8\).

For the angular comparison, all effective models start from the same extracted state nearest \(0.5T\), before the ramp. Final-tail windows exclude four cycles of the minimum carrier frequency at both ends; constant controls are evaluated over the same absolute interval as their driven partner. Radial maxima are found from \(|\bm R|^2\) with minimum spacing \(0.3T\) and prominence 5\% of its trace range, then refined by roots of a cubic spline derivative. At least three maxima are required. The line angle is \(\tfrac12\operatorname{unwrap}[2\operatorname{atan2}(Y,X)]\), evaluated at the maxima; its unweighted linear-fit slope defines \(\omega\). Twice the mean spacing of consecutive maxima defines the signed full period.

For a protocol \({\cal P}\), let \(w_{X,{\cal P}}\) be the absolute difference between slopes extracted with the two full window widths, for \(X=\mathrm{RF}\) or model \(M\). Let \(b_v\) be the largest observed RF step/mesh difference for the field representation \(v\); the \(n=4+n=8\) control inherits the observed N48 budget. Define
\begin{align}
 s_{\cal P}&=w_{\mathrm{RF},{\cal P}}+w_{M,{\cal P}}+b_v,\\
 s_{\rm pair}&=s_{\cal P}+w_{\mathrm{RF},0}+w_{M,0},\\
 \epsilon_{\rm abs}&=\max(0.05|\Delta\omega_{\mathrm{RF}}|,2s_{\cal P}),\\
 \epsilon_{\rm pair}&=\max(0.05|\Delta\omega_{\mathrm{RF}}|,2s_{\rm pair}).
\end{align}
The index 0 denotes the same-age stationary control, and \(\Delta\omega_{\mathrm{RF}}\) is its RF-subtracted response. The primary test compares the absolute driven-model slope with RF using \(\epsilon_{\rm abs}\); the secondary test compares their separately control-subtracted changes using \(\epsilon_{\rm pair}\). The 4/17 and 17/17 counts therefore test different errors. These are deterministic sensitivity-based tolerances. The conservative F-versus-I discrimination additionally requires the absolute-error improvement to exceed twice the sum of their sensitivities and to be reproduced for both directions in the pure order-four field.

For AM, pre-pulse energy is averaged over \(0.1T\leq t\leq0.9T\). Post-pulse energy is averaged from four RF periods after the pulse ends to four RF periods before the horizon. AM turning radii use mean detected slow-radius maxima in that post interval, with prominence \(0.1a_0\), without the angular analysis's spline refinement. Selected measurement and schedule implementations are included with the accompanying source material.''')
    replace(r'where \(k\) is the replicate index used in the implementation.',r'where \(k=0,\ldots,7\) indexes the independent scrambles.')
    replace('The supplied record reports 23 ensemble-associated tests, 49 transfer-associated tests, 57 angular-associated tests, and 64 AM-associated tests passing. These counts document checks of the computational workflow. They are neither new trajectory denominators nor physical validation, and do not supply uniform numerical uncertainty across all conditions.\n','')
    replace(r'3.14\times10^{-5}',r'3.13\times10^{-5}')
    replace(r'7.97\times10^{-6}',r'7.96\times10^{-6}')
    replace('For the supplied pure rotating order-four convention','For the pure rotating order-four convention')
    replace('No additional numerical coefficient for \\(\\gamma\\) is inferred beyond its supplied field-specific definition.',
            r'The radial coefficient \(\gamma\) is defined by Eq.~\eqref{eq:pure_vector} for that pure field.')
    replace('give the complete supplied normalization-radius and RF-phase checks','give the normalization-radius and RF-phase checks')
    replace('retains the supplied transfer values','retains the transfer values')
    replace('not numerically specified in the supplied record','not included in the selected transfer summary')
    replace(r'Five of six pass the original sign/10\% criterion, but transfer has substantive limits.',
            r'A transfer case passes when it remains retained, preserves the nominal response sign, and meets the practical effect threshold of Eq.~\eqref{eq:delta}, including \(|\delta|\geq0.1\) and the sensitivity check. Five of six cases pass. The 10\% threshold refers to the response magnitude, not to relative prediction error.')
    replace(r'Five of six transfer conditions pass the original sign/10\% rule.',
            r'Five of six transfer conditions remain retained, keep the nominal sign, and meet the response-magnitude/sensitivity rule.')
    replace(r'The smooth envelope has an initial hold \(1T\), rise \(0.5T\), plateau \(4T\), fall \(0.5T\), and final hold \(2T\).',
            r'''The smooth envelope has an initial hold \(1T\), rise \(0.5T\), plateau \(4T\), fall \(0.5T\), and final hold \(2T\). Explicitly, using the clipped smoothstep \(h\) from Eq.~\eqref{eq:ramp}, the nominal gate is
\begin{equation}
 g(t)=h\!\left(\frac{t-T}{0.5T}\right)
      -h\!\left(\frac{t-5.5T}{0.5T}\right).
\end{equation}''')
    replace(r'% Flush main-text figures and tables before the conclusions.'+'\n'+r'\clearpage'+'\n','')
    text=re.sub(r'\\begin\{acknowledgments\}.*?\\end\{acknowledgments\}\s*','% Actual funding and acknowledgments require author information.\n\n',text,flags=re.S)
    start=text.index(r'\section*{Data availability}');end=text.index('% Optional appendices',start)
    text=text[:start]+r'''\section*{Data availability}
The accompanying draft package contains selected numerical tables, field quadratures, figure files, claim-to-source mappings, and selected measurement code. Large RF trajectory arrays and finite-element meshes are not included. No public data-deposit identifier is assigned to this draft. A final public-release and access statement requires author verification.

\section*{Use of artificial intelligence}
PaperOrchestra and OpenAI Codex assisted with literature organization, drafting, and editing. The numerical results come from the separately recorded simulation study. This disclosure and the final manuscript require review by the named authors before submission.

'''+text[end:]
    replace(r'\bibliography{references}'+'\n','')
    replace('% Appendices follow the references on a fresh page, as requested.'+'\n'+r'\clearpage'+'\n','')
    # Prefer the genuine vector versions supplied with the research figures.
    for image in ('01_geometry','04_chirp_robustness','05_paired_angular_response','06_canonical_memory','07_am_response_map','08_am_transfer'):
        replace(image+'.png',image+'.pdf')
    replace('The small D contrast is unresolved at its upper interval endpoint and includes the stated normalization difference.',
            'The D contrast is statistically unresolved and includes the stated normalization difference.')
    replace('Compensated down/up ramps last 1, 5, or 15 initial R periods, with closed down/up cycles also tested.',
            r'For pure \(n=4\) and full N48, down-ramps last \(1T,5T,15T\), up-ramps last \(1T,5T\), and closed cycles have two \(1T\) or two \(5T\) legs. The \(n=4+n=8\) panel uses \(5T\) down, up, and closed-cycle protocols only. Here \(T=T_R=1.493825\) ms is the common protocol reference period. Initial and final holds last \(2T\) and \(4T\); cycles add a \(2T\) hold between their legs. Constant controls extend to \(21T\).')
    # Retain integer counts and full-precision source tables; round displayed
    # retention estimates to the precision useful beside their intervals.
    numbers={'26.171875':'26.17','24.620357':'24.62','27.723393':'27.72',
      '86.669922':'86.67','22.802734':'22.80','60.498047':'60.50',
      '85.455040':'85.46','87.884804':'87.88','21.658904':'21.66','23.946565':'23.95','59.671190':'59.67','61.324904':'61.32',
      '63.867188':'63.87','62.449060':'62.45','65.285315':'65.29',
      '86.718750':'86.72','86.71875':'86.72','12.890625':'12.89','87.597656':'87.60','0.878906':'0.88',
      '79.785156':'79.79','23.339844':'23.34','71.386719':'71.39','60.058594':'60.06','60.839844':'60.84',
      '8.398438':'8.40','63.378906':'63.38','87.109375':'87.11','28.906250':'28.91','59.765625':'59.77','85.546875':'85.55',
      '20.703125':'20.70','86.328125':'86.33','27.734375':'27.73','70.703125':'70.70','23.046875':'23.05',
      '61.328125':'61.33','85.937500':'85.94','24.218750':'24.22','70.312500':'70.31',
      '4.642501':'4.643','1.221435':'1.221','3.240596':'3.241','4.645116':'4.645','0.690490':'0.690','4.692195':'4.692',
      '1.493824862606':'1.493825','4.212237512382':'4.212238'}
    for old in sorted(numbers,key=len,reverse=True):
        count=text.count(old)
        if count:text=text.replace(old,numbers[old]);changes.append(dict(old=old,new=numbers[old],occurrences=count,kind='display_rounding'))
    replace('A sensitivity panel changes only the matching radius',
            r'Figure~\ref{fig:profiles} in Appendix~\ref{app:additional} displays the full-field scalar profiles and their angular ranges. A sensitivity panel changes only the matching radius')
    replace('Thirteen failures remain, and the conservative down/up discrimination requirement is unmet.',
            r'Thirteen failures remain, and the conservative down/up discrimination requirement is unmet. Figure~\ref{fig:absolute_angular} in Appendix~\ref{app:additional} shows the absolute comparison alongside the paired main-text diagnostic.')
    extra=r'''\section{Additional potential profiles and absolute angular comparison}
\label{app:additional}
The profiles in Fig.~\ref{fig:profiles} expose the limitation of matching at one radius: the angular means coincide locally while their radial powers and angular ranges differ. These leading frozen scalar curves organize the comparison; the retention outcomes were computed with the full RF equations.
\begin{figure*}[t]
 \centering
 \includegraphics[width=0.9\textwidth]{S01_potential_profiles.png}
 \caption{Leading frozen pseudopotential profiles of full spatial-order-48 R/S/D fields at the 4 mm matching normalization. Lines show angular means and shading the angular ranges, normalized to the mean R potential at 4 mm. The leading radial powers are six for R/S and ten for D. Scalar profiles alone do not predict the full-RF finite-time acceptance or establish a barrier-based loss mechanism.}
 \label{fig:profiles}
\end{figure*}
Figure~\ref{fig:absolute_angular} retains the stronger absolute-error assessment. Its failures are compatible with an accurate change relative to a separately biased stationary control; the two tests answer different questions.
\begin{figure*}[t]
 \centering
 \includegraphics[width=0.9\textwidth]{S03_absolute_angular_limits.pdf}
 \caption{Absolute angular slopes and coordinate discrepancies of B/F/I effective approximations against full RF dynamics. Model I meets the primary absolute-slope criterion in only 4/17 transitions, and steady-drive bias persists in the pure order-four field. This failed stronger test accompanies the successful secondary paired diagnostic in Fig.~\ref{fig:paired_angular}. Extraction and mesh/step sensitivities are deterministic comparisons, not statistical confidence intervals or continuum bounds.}
 \label{fig:absolute_angular}
\end{figure*}

\bibliography{references}
'''
    replace(r'\end{document}',extra+'\n'+r'\end{document}')
    replace('the angular means coincide locally while their radial powers and angular ranges differ.',
            'the R and D angular means are matched locally while their radial powers and angular ranges differ.')
    path.write_text('% Editorial review revision 1\n'+text,encoding='utf-8')
    snapshot=P/'methods_snapshot';snapshot.mkdir(exist_ok=True);sources={}
    for name in ('src/three_phase_trap/control_analysis.py','src/three_phase_trap/chirped_effective.py',
                 'src/three_phase_trap/amplitude_modulation.py','scripts/analyze_article_control_stage4.py',
                 'scripts/analyze_article_control_stage5.py','scripts/run_article_control_stage4.py',
                 'docs/ARTICLE_CONTROL_STAGE4_PROTOCOL_RU.md'):
        target=snapshot/Path(name).name;shutil.copyfile(ROOT/name,target);sources[name]=sha(target)
    (snapshot/'source_hashes.json').write_text(json.dumps(sources,indent=2)+'\n',encoding='utf-8')
    (P/'editorial_changes.json').write_text(json.dumps(dict(before_sha256=before,after_sha256=sha(path),
        changes=changes,measurement_source_hashes=sources,additional_figure_assets=['S01_potential_profiles.png','S03_absolute_angular_limits.pdf']),
        ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Applied editorial revision:',len(changes),'replacements; source',sha(path))

if __name__=='__main__':main()
