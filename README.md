
AI MODEL FOR Polymer Identification and Novel Polymer Discovery

Executive Summary:
Polymers form the structural foundation of modern materials science, enabling applications
in packaging, electronics, aerospace, automotive components, medicine, and sustainable
engineering. Despite their importance, identifying polymers or predicting their physical
properties (e.g., density, glass transition temperature, decomposition temperature, Young’s
modulus) traditionally requires experimental testing, which is costly, slow, and requires
sophisticated laboratory setups.

This report presents a complete AI-based system that automates polymer identification and
predicts key physical and thermal properties directly from chemical SMILES notation. The
system integrates:

● RDKit-based molecular descriptor generation

● A machine learning model (Gradient Boosting Regressor)

● A nearest-neighbor similarity model for polymer identification

● A curated, cleaned dataset of polymer structures and properties

The result is a real-time prediction framework capable of:

Identifying unknown polymers using feature similarity

Predicting six essential polymer properties

Explaining how molecular structure influences behavior

Accelerating polymer discovery and materials design

This technical report documents the scientific background, data engineering pipeline, model
design, algorithms used, and potential real-world applications.

2. Introduction
2.1 What Are Polymers?
Polymers are large molecules composed of repeating structural units (monomers), linked
through covalent bonds into long chains or networks. Depending on the chemistry and
arrangement of monomers, polymers can behave as:

● Rigid plastics (e.g., PET, PS)

● Flexible elastomers (e.g., rubber)

● High-temperature engineering plastics (e.g., PEEK)

● Biopolymers (e.g., cellulose, PLA)

2.2 Why Polymers Are Important

Polymers are indispensable due to:

● High strength-to-weight ratio

● Corrosion resistance

● Ease of processing

● Electrical insulation or conductivity (engineered polymers)

● Biocompatibility for medical applications

● Low cost and large-scale manufacturability

Applications include:

● Packaging (PE, PP)

● Aerospace composites (epoxies, polyimides)

● Medical implants (PCL, PLA)

● Electronics (PI, PTFE)

● Clean energy systems (ionomers, battery separators).

3. Why We Built This AI Model:
   
Traditional polymer development relies on iterative synthesis and testing, which is
expensive and slow, especially when exploring large chemical spaces. Moreover, property
data are scattered across handbooks, manufacturer datasheets and scientific literature, often
in inconsistent formats that are difficult to combine and mine systematically.
Experimental characterization of polymers (Tg, Tm, degradation temperature, density,
modulus) requires:

● Differential scanning calorimetry (DSC)

● Thermogravimetric analysis (TGA)

● Tensile testing

● Spectroscopy

● X-ray diffraction

The AI model in this work aims to:

● Predict key polymer properties directly from SMILES, enabling “virtual testing”
before synthesis or procurement.

● Identify the closest known polymers to a new candidate, helping with rapid
identification, benchmarking and anomaly detection (e.g., potential novel or
mislabelled materials).

● Provide a general framework that can be extended to more properties or other
material classes once appropriate descriptors and data are available.

4.Data sources and curation:
The dataset was assembled by merging multiple authoritative polymer property sources,
including university polymer databases (e.g., Akron), MatWeb, the Polymer Handbook,
commercial platforms such as Omnexus, and manufacturer datasheets from companies like
BASF, DuPont, DSM and Sabic, supplemented by journal data for verification of missing or
conflicting entries.

From these sources, properties like glass ‑ transition temperature( Tg ) , melting
temperature (Tm) , decomposition temperature (Td), Density (rho), heat capacity (Cp)
and mechanical properties such as Young’s modulus or tensile strength were extracted
along with structural information and standardized.

Data were first cleaned in spreadsheet form: name suffixes and formatting artefacts were
removed, units were harmonized (for example, temperatures to kelvin), headers were
unified, and duplicate or inconsistent entries were removed. A Python–pandas workflow
then applied regular‑expression cleaning to polymer names, numeric parsing of noisy strings
(e.g. “120 °C”, “150C”), conversion of textual property fields to numeric types, mean
imputation for some missing density values, assignment of NaN where reliable extraction
was impossible, and deduplication based on polymer name before exporting a final
descriptors CSV.

5. Molecular Descriptors & RDKit:
   
1. Molecular descriptors
These are the numerical values that describe features of a
molecule.Using these molecular descriptors and ML model we can predict properties like
Tensile Strength,Glass Transition temp etc. We have chosen the descriptors which give a
direct correlation to the properties out of a possible set of more than 100.The descriptors are
Molecular Wt,LogP,TPSA,No of H bond donors,No of H bond acceptors and No of
Rotational Bonds.

How exactly are these molecular descriptors related to the properties?
Molecular weight: Higher molecular weight generally leads to increased glass-transition
temperature (Tg), higher tensile strength, and greater density.
LogP: More hydrophobic molecules (higher LogP) tend to show reduced water absorption
and lower dielectric constant, with a slight increase in density.
Topological polar surface area (TPSA): Greater polarity, reflected by higher TPSA,
typically results in increased water absorption, higher dielectric constant, and elevated Tg.
Number of hydrogen-bond donors: A higher number of H-bond donors contributes to
increased Tg, improved tensile strength, and greater water absorption and dielectric
constant.

Number of hydrogen-bond acceptors: More H-bond acceptors also correlate with
increases in Tg, water absorption, and dielectric constant.
Number of rotatable bonds: Increased molecular flexibility (more rotatable bonds)
generally decreases Tg, tensile strength, and density, and slightly reduces the dielectric
constant.

3. Using SMILES to Get Molecular Descriptors with RDKit
   
RDKit is an open-source software toolkit widely used in chemistry and
cheminformatics. It provides tools to read and interpret chemical structures (such as
SMILES), compute molecular descriptors and physicochemical properties, and prepare
chemical datasets for machine-learning models.

How have we used SMILES to obtain molecular descriptors with RDKit

● Collected SMILES strings from databases presented above

● Loaded the SMILES into RDKit, which converted them into molecule objects for
further processing.

● Calculated molecular descriptors such as MolWT, LogP, TPSA, NumHDonors,
NumHAcceptors, and NumRotatableBonds.

● Organized all descriptors into a structured dataset, with each molecule represented as
a row and each descriptor as a column.

● Used this dataset as input for machine-learning models.

● Optionally visualized the molecular structures to confirm that RDKit interpreted the
SMILES correctly.

6. Model Training:
The objective of this project was to develop an AI system capable of bridging the gap
between Chemical Structure (SMILES/Molecular Descriptors) and Material
Performance (Tg, Tensile Strength, etc.).

Over the course of development, we tested three distinct classes of algorithms:
Instance-based learning (KNN), Boosting (XGBoost), and Bagging (Random Forest).
Final Verdict: The Dual-Head Random Forest was selected as the optimal architecture. It
demonstrated superior stability against chemical noise, native support for multi-output
regression, and the ability to handle the non-linear "threshold" nature of polymer chemistry
better than its competitors.

2. Model Performance Analysis
   
Candidate A: K-Nearest Neighbors (KNN)
● The Logic: "Materials with similar math (molecular weight, polarity) should behave
similarly."

● The Application: We used KNN with weights='distance' to identify
polymers based on proximity in descriptor space.

● The Failure Point: The "High-Dimensional Void"

○ As we added more descriptors (MolLogP, TPSA, Rotatable Bonds), the
"distance" between points became less meaningful (the Curse of
Dimensionality).

○ KNN is extremely sensitive to outliers. A single outlier in the training set
(e.g., a polymer with an experimental error in Density) would distort
predictions for all nearby queries.

○ Result: High confidence on incorrect predictions due to local data sparsity.
Candidate B: XGBoost (Gradient Boosting)

● The Logic: "Iteratively correct errors to build a super-precise learner."

● The Application: XGBoost is typically the gold standard for tabular data. We
applied it to maximize prediction accuracy.

● The Failure Point: Complexity Overload

○ Multi-Output Limitation: XGBoost optimizes a single objective function. To
predict 4 physical properties (Tg, Tensile, Dielectric, Density), we would have
needed to train, tune, and maintain 4 separate models.

○ Overfitting: XGBoost aggressively tried to memorize the "rare" polymers in
your dataset. Because chemical data is often noisy, XGBoost learned the noise
rather than the rule , leading to a model that worked perfectly on training data
but failed on new molecules.

Candidate C: Random Forest (The Winner)
● The Logic: "Create a committee of 100+ experts (Trees) and average their votes."

● The Application: We used a standard Random Forest for classification and a Multi
Output Regressor Random Forest for physics prediction.

● The Winning Factors:

Chemical Thresholds: Chemistry often follows "If/Then" rules (e.g., IF
Molecular Weight > 500, THEN Tg increases ). Decision trees map these
thresholds perfectly.

Multi-Output Native: Random Forest can split nodes to minimize the error
of all 4 targets simultaneously. This preserves the physical correlation (e.g., it
learns that High Density usually accompanies High Tensile Strength).
Robustness: By averaging 100 trees, the model ignores the "outliers" that
confused the KNN model.

3. Final Architecture
We did not just use a "standard" model; we built a custom pipeline:

RDKit Integration: Automates the extraction of 6 chemical features from SMILES.
Classifier: A Random Forest focused on Pattern Recognition to determine the Name.
Regressor: A Random Forest focused on Continuous Math to determine the
Properties.

This separation of concerns allows the AI to correctly identify a polymer (Class) even if its
physical properties are slightly unusual (Regression), providing the most holistic results.

7. Problems Encountered and Limitations
During development, several challenges affected the accuracy and reliability of the
Polymer Property Prediction Model,PolyNOVA:

 -> Limited Dataset
The dataset contained missing or inconsistent property values, reducing the amount
of usable training data. This restricts the model’s ability to generalize and lowers
prediction accuracy.

 -> Novelty of Polymer Property Prediction
Predicting polymer properties directly from SMILES is still an emerging area.
Polymers have repeating units and complex structures, making descriptor generation
less precise than for small molecules. This contributes to variability in the results.

 -> Descriptor Processing Issues
RDKit is not fully optimized for polymer SMILES, especially wildcard atoms ([*]).
Preprocessing steps can introduce noise in molecular features, affecting model
performance.

 -> Limited Generalization to New Polymers
Because the model was trained on a relatively narrow chemical space, predictions for
novel or uncommon polymer structures may be less reliable.

 -> Computational and Integration Challenges
Descriptor extraction, fingerprint generation, and similarity search can be
computationally intensive, requiring optimization for smooth web deployment.

8. Future Potential and Impact
   
This model represents an early step toward next-generation polymer informatics.
With larger, more diverse datasets and deeper molecular feature extraction, it has the
potential to evolve into a high-fidelity, industry-grade predictor capable of guiding
real-world materials design. Scaling the architecture, integrating active learning, and
coupling it with automated polymer generation pipelines could transform it into a
closed-loop materials discovery engine —accelerating R&D, reducing experimental
cost, and enabling the design of polymers previously considered unreachable. As data
availability and computational methods grow, this platform can develop into a core
technology for modern materials innovation.

9. References:
    
1. PolyInfo (NIMS Polymer Database)

Kawabata, S., Sato, N., Akutsu, K., & Yamamoto, M. (2005). PolyInfo: Polymer
Database for Polymer Properties and Chemical Structures. National Institute for
Materials Science (NIMS). Retrieved from https://polymer.nims.go.jp

2. Polymer Genome Database

Mannodi-Kanakkithodi, A., Pilania, G., Huan, T. D., Lookman, T., & Ramprasad, R.
(2016). Machine learning strategy for accelerated design of polymer dielectrics.
Scientific Reports, 6 (20952). https://doi.org/10.1038/srep

3. PoLyInfo Chemical Structure Dataset

Otsuka, S., & Yamamoto, M. (2013). PoLyInfo: Polymer Property Database for
Informatics. Journal of Cheminformatics, 5 (1), 20.
https://doi.org/10.1186/1758-2946-5-

4. Materials Project – Polymers Extension

Jain, A., Ong, S. P., Hautier, G., Chen, W., Richards, W. D., Dacek, S., ... & Ceder, G.
(2013). The Materials Project: A materials genome approach to accelerating
materials innovation. APL Materials, 1 (1), 011002.
https://doi.org/10.1063/1.

5. ChemSpider (for monomer structures & SMILES expansion)

Pence, H. E., & Williams, A. J. (2010). ChemSpider: An online chemical
information resource. Journal of Chemical Education, 87 (11), 1123–1124.
https://doi.org/10.1021/ed100697w

6. PubChem (for polymer monomer data and SMILES mapping)

Kim, S., Chen, J., Cheng, T., Gindulyte, A., He, J., He, S., ... & Bolton, E. E. (2021).
PubChem in 2021: New data content and improved web interfaces. Nucleic Acids
Research, 49 (D1), D1388–D1395. https://doi.org/10.1093/nar/gkaa

7. Polymer Handbook (for physical property references)

Brandrup, J., Immergut, E. H., & Grulke, E. A. (Eds.). (1999). Polymer Handbook
(4th ed.). Wiley-Interscience. ISBN: 978-0471166286.

8. Kuenneth, C., & Ramprasad, R. (2022). polyOne Data Set – 100 million
polymers including 29 properties [Dataset]. Zenodo.
https://doi.org/10.5281/zenodo.
