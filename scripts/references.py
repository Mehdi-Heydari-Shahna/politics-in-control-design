"""Verified reference list (Nature style).  Each entry was checked against an
indexing service or the publisher record on 20 Nov 2026 (see the verification
log in memo/design_memo.tex).  Do not add an entry without checking it."""

REFS = {
    # ---------------------------------------------------------- collective decisions
    "knight1986": r"Knight, J. C. \& Leveson, N. G. An experimental evaluation of the assumption of independence in multiversion programming. \textit{IEEE Trans. Softw. Eng.} \textbf{SE-12}, 96--109 (1986).",
    "avizienis1985": r"Avizienis, A. The \textit{N}-version approach to fault-tolerant software. \textit{IEEE Trans. Softw. Eng.} \textbf{SE-11}, 1491--1501 (1985).",
    "ladha1992": r"Ladha, K. K. The Condorcet jury theorem, free speech, and correlated votes. \textit{Am. J. Polit. Sci.} \textbf{36}, 617--634 (1992).",
    "nitzan1982": r"Nitzan, S. \& Paroush, J. Optimal decision rules in uncertain dichotomous choice situations. \textit{Int. Econ. Rev.} \textbf{23}, 289--297 (1982).",
    "couzin2005": r"Couzin, I. D., Krause, J., Franks, N. R. \& Levin, S. A. Effective leadership and decision-making in animal groups on the move. \textit{Nature} \textbf{433}, 513--516 (2005).",
    "conradt2003": r"Conradt, L. \& Roper, T. J. Group decision-making in animals. \textit{Nature} \textbf{421}, 155--158 (2003).",
    "seeley2012": r"Seeley, T. D. et al. Stop signals provide cross inhibition in collective decision-making by honeybee swarms. \textit{Science} \textbf{335}, 108--111 (2012).",
    "prelec2017": r"Prelec, D., Seung, H. S. \& McCoy, J. A solution to the single-question crowd wisdom problem. \textit{Nature} \textbf{541}, 532--535 (2017).",
    "moscovici1969": r"Moscovici, S., Lage, E. \& Naffrechoux, M. Influence of a consistent minority on the responses of a majority in a color perception task. \textit{Sociometry} \textbf{32}, 365--380 (1969).",
    "valentini2017": r"Valentini, G., Ferrante, E. \& Dorigo, M. The best-of-\textit{n} problem in robot swarms: formalization, state of the art, and novel perspectives. \textit{Front. Robot. AI} \textbf{4}, 9 (2017).",
    "black1948": r"Black, D. On the rationale of group decision-making. \textit{J. Polit. Econ.} \textbf{56}, 23--34 (1948).",
    # ---------------------------------------------------------- arbitration precedents
    "seto1998": r"Seto, D., Krogh, B., Sha, L. \& Chutinan, A. The Simplex architecture for safe online control system upgrades. In \textit{Proc. 1998 American Control Conference} 3504--3508 (IEEE, 1998).",
    "sha2001": r"Sha, L. Using simplicity to control complexity. \textit{IEEE Softw.} \textbf{18}, 20--28 (2001).",
    "wabersich2021": r"Wabersich, K. P. \& Zeilinger, M. N. A predictive safety filter for learning-based control of constrained nonlinear dynamical systems. \textit{Automatica} \textbf{129}, 109597 (2021).",
    "ames2017": r"Ames, A. D., Xu, X., Grizzle, J. W. \& Tabuada, P. Control barrier function based quadratic programs for safety critical systems. \textit{IEEE Trans. Autom. Control} \textbf{62}, 3861--3876 (2017).",
    "morse1996": r"Morse, A. S. Supervisory control of families of linear set-point controllers---Part I. Exact matching. \textit{IEEE Trans. Autom. Control} \textbf{41}, 1413--1431 (1996).",
    "narendra1997": r"Narendra, K. S. \& Balakrishnan, J. Adaptive control using multiple models. \textit{IEEE Trans. Autom. Control} \textbf{42}, 171--187 (1997).",
    "hespanha2003": r"Hespanha, J. P., Liberzon, D. \& Morse, A. S. Hysteresis-based switching algorithms for supervisory control of uncertain systems. \textit{Automatica} \textbf{39}, 263--272 (2003).",
    "jacobs1991": r"Jacobs, R. A., Jordan, M. I., Nowlan, S. J. \& Hinton, G. E. Adaptive mixtures of local experts. \textit{Neural Comput.} \textbf{3}, 79--87 (1991).",
    "wolpert1998": r"Wolpert, D. M. \& Kawato, M. Multiple paired forward and inverse models for motor control. \textit{Neural Netw.} \textbf{11}, 1317--1329 (1998).",
    "brooks1986": r"Brooks, R. A. A robust layered control system for a mobile robot. \textit{IEEE J. Robot. Autom.} \textbf{2}, 14--23 (1986).",
    "rosenblatt1997": r"Rosenblatt, J. K. DAMN: a distributed architecture for mobile navigation. \textit{J. Exp. Theor. Artif. Intell.} \textbf{9}, 339--360 (1997).",
    "liberzon1999": r"Liberzon, D. \& Morse, A. S. Basic problems in stability and design of switched systems. \textit{IEEE Control Syst. Mag.} \textbf{19}, 59--70 (1999).",
    # ---------------------------------------------------------- the five source designs
    "doyle1989": r"Doyle, J. C., Glover, K., Khargonekar, P. P. \& Francis, B. A. State-space solutions to standard $\mathcal{H}_2$ and $\mathcal{H}_\infty$ control problems. \textit{IEEE Trans. Autom. Control} \textbf{34}, 831--847 (1989).",
    "utkin1977": r"Utkin, V. I. Variable structure systems with sliding modes. \textit{IEEE Trans. Autom. Control} \textbf{22}, 212--222 (1977).",
    "mayne2005": r"Mayne, D. Q., Seron, M. M. \& Rakovi\'c, S. V. Robust model predictive control of constrained linear systems with bounded disturbances. \textit{Automatica} \textbf{41}, 219--224 (2005).",
    "slotine1987": r"Slotine, J.-J. E. \& Li, W. On the adaptive control of robot manipulators. \textit{Int. J. Robot. Res.} \textbf{6}, 49--59 (1987).",
    "ohnishi1996": r"Ohnishi, K., Shibata, M. \& Murakami, T. Motion control for advanced mechatronics. \textit{IEEE/ASME Trans. Mechatron.} \textbf{1}, 56--67 (1996).",
    # ---------------------------------------------------------- learning
    "ross2011": r"Ross, S., Gordon, G. J. \& Bagnell, J. A. A reduction of imitation learning and structured prediction to no-regret online learning. \textit{Proc. Mach. Learn. Res.} \textbf{15}, 627--635 (2011).",
    "cho2014": r"Cho, K. et al. Learning phrase representations using RNN encoder--decoder for statistical machine translation. In \textit{Proc. 2014 Conference on Empirical Methods in Natural Language Processing} 1724--1734 (ACL, 2014).",
    "hertneck2018": r"Hertneck, M., K\"ohler, J., Trimpe, S. \& Allg\"ower, F. Learning an approximate model predictive controller with guarantees. \textit{IEEE Control Syst. Lett.} \textbf{2}, 543--548 (2018).",
    # ---------------------------------------------------------- invariance and estimation
    "blanchini1999": r"Blanchini, F. Set invariance in control. \textit{Automatica} \textbf{35}, 1747--1767 (1999).",
    "bertsekas1971": r"Bertsekas, D. P. \& Rhodes, I. B. Recursive state estimation for a set-membership description of uncertainty. \textit{IEEE Trans. Autom. Control} \textbf{16}, 117--128 (1971).",
    "kolmanovsky1998": r"Kolmanovsky, I. \& Gilbert, E. G. Theory and computation of disturbance invariant sets for discrete-time linear systems. \textit{Math. Probl. Eng.} \textbf{4}, 317--367 (1998).",
    "mayne2006": r"Mayne, D. Q., Rakovi\'c, S. V., Findeisen, R. \& Allg\"ower, F. Robust output feedback model predictive control of constrained linear systems. \textit{Automatica} \textbf{42}, 1217--1222 (2006).",
    # ---------------------------------------------------------- teacher implementation
    "limon2010": r"Limon, D., Alvarado, I., Alamo, T. \& Camacho, E. F. Robust tube-based MPC for tracking of constrained linear systems with additive disturbances. \textit{J. Process Control} \textbf{20}, 248--260 (2010).",
    "slotine1983": r"Slotine, J.-J. \& Sastry, S. S. Tracking control of non-linear systems using sliding surfaces, with application to robot manipulators. \textit{Int. J. Control} \textbf{38}, 465--492 (1983).",
    "sariyildiz2015": r"Sariyildiz, E. \& Ohnishi, K. Stability and robustness of disturbance-observer-based motion control systems. \textit{IEEE Trans. Ind. Electron.} \textbf{62}, 414--422 (2015).",
    "hanus1987": r"Hanus, R., Kinnaert, M. \& Henrotte, J.-L. Conditioning technique, a general anti-windup and bumpless transfer method. \textit{Automatica} \textbf{23}, 729--739 (1987).",
    "huber1964": r"Huber, P. J. Robust estimation of a location parameter. \textit{Ann. Math. Stat.} \textbf{35}, 73--101 (1964).",
    # ---------------------------------------------------------- statistics and reporting
    "glasserman1992": r"Glasserman, P. \& Yao, D. D. Some guidelines and guarantees for common random numbers. \textit{Manag. Sci.} \textbf{38}, 884--908 (1992).",
    "schuirmann1987": r"Schuirmann, D. J. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. \textit{J. Pharmacokinet. Biopharm.} \textbf{15}, 657--680 (1987).",
    "berger1982": r"Berger, R. L. Multiparameter hypothesis testing and acceptance sampling. \textit{Technometrics} \textbf{24}, 295--300 (1982).",
    "holm1979": r"Holm, S. A simple sequentially rejective multiple test procedure. \textit{Scand. J. Stat.} \textbf{6}, 65--70 (1979).",
    "nosek2018": r"Nosek, B. A., Ebersole, C. R., DeHaven, A. C. \& Mellor, D. T. The preregistration revolution. \textit{Proc. Natl Acad. Sci. USA} \textbf{115}, 2600--2606 (2018).",
    "wong2011": r"Wong, B. Points of view: color blindness. \textit{Nat. Methods} \textbf{8}, 441 (2011).",

    # ---------------------------------------------------------- added in revision (checked 22 Nov 2026: publisher pages or Crossref records)
    "galton1907": r"Galton, F. Vox populi. \textit{Nature} \textbf{75}, 450--451 (1907).",
    "fishburn1976": r"Fishburn, P. C. \& Gehrlein, W. V. Borda's rule, positional voting, and Condorcet's simple majority principle. \textit{Public Choice} \textbf{28}, 79--88 (1976).",
    "tideman1987": r"Tideman, T. N. Independence of clones as a criterion for voting rules. \textit{Soc. Choice Welf.} \textbf{4}, 185--206 (1987).",
    "genest1986": r"Genest, C. \& Zidek, J. V. Combining probability distributions: a critique and an annotated bibliography. \textit{Stat. Sci.} \textbf{1}, 114--135 (1986).",
    "list2001": r"List, C. \& Goodin, R. E. Epistemic democracy: generalizing the Condorcet jury theorem. \textit{J. Polit. Philos.} \textbf{9}, 277--306 (2001).",
    "hong2004": r"Hong, L. \& Page, S. E. Groups of diverse problem solvers can outperform groups of high-ability problem solvers. \textit{Proc. Natl Acad. Sci. USA} \textbf{101}, 16385--16389 (2004).",
    "yeh1996": r"Yeh, Y. C. Triple-triple redundant 777 primary flight computer. In \textit{Proc. 1996 IEEE Aerospace Applications Conference} Vol. 1, 293--307 (IEEE, 1996).",
    "safonov1997": r"Safonov, M. G. \& Tsao, T.-C. The unfalsified control concept and learning. \textit{IEEE Trans. Autom. Control} \textbf{42}, 843--847 (1997).",
    "blom1988": r"Blom, H. A. P. \& Bar-Shalom, Y. The interacting multiple model algorithm for systems with Markovian switching coefficients. \textit{IEEE Trans. Autom. Control} \textbf{33}, 780--783 (1988).",
    "alshiekh2018": r"Alshiekh, M. et al. Safe reinforcement learning via shielding. \textit{Proc. AAAI Conf. Artif. Intell.} \textbf{32}, 2669--2678 (2018).",
    "pannocchia2003": r"Pannocchia, G. \& Rawlings, J. B. Disturbance models for offset-free model-predictive control. \textit{AIChE J.} \textbf{49}, 426--437 (2003).",
    "stellato2020": r"Stellato, B., Banjac, G., Goulart, P., Bemporad, A. \& Boyd, S. OSQP: an operator splitting solver for quadratic programs. \textit{Math. Program. Comput.} \textbf{12}, 637--672 (2020).",
    # added for the second study; verified against publisher records (DOI 10.1016/0005-1098(90)90018-D; 10.1016/j.arcontrol.2004.12.002)
    "frank1990": r"Frank, P. M. Fault diagnosis in dynamic systems using analytical and knowledge-based redundancy: a survey and some new results. \textit{Automatica} \textbf{26}, 459--474 (1990).",
    "isermann2005": r"Isermann, R. Model-based fault-detection and diagnosis: status and applications. \textit{Annu. Rev. Control} \textbf{29}, 71--85 (2005).",
}
