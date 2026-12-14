# Sources of gain and stability limits of quality routing in multi-disease retinal screening

**A component-attribution study on RFMiD real pixels with four training replicates and inference-time interventions**

---

## Abstract

**Background.** Colour fundus photography is the lowest-cost entry point for multi-disease screening. Combining several frozen vision foundation models and introducing image quality at the fusion stage is a feasible engineering design. The public implementation fixes the quality weights for good, usable and poor images at 1, 0.5 and 0, and fits a binary classification head for each disease in turn.

**Problem.** Once the quality weights are made learnable, a single training run cannot tell whether any gain comes from inference-time weighting or from a change in the training trajectory. Most reported ablations are point estimates from one training run, in which training randomness and test-sampling noise are mixed together.

**Methods.** We froze the encoders on 3200 real fundus images from the RFMiD dataset and built six experimental arms. Three backbone slots were filled by ImageNet-pretrained Swin Transformer V2-B, ViT-B/16 and ViT-S/16. The six arms covered fixed weights, monotone bounded routing, free linear routing, a masked shared multi-label head and quality-conditioned backbone routing. Each arm was trained independently four times, the reported epoch was selected by validation macro-averaged AUROC, and the test set was used only for scoring. Evaluation covered discrimination, calibration, frozen operating points and clinical utility. Two further inference-time interventions rewrote the router weights back to their fixed values and replaced the backbone mixing proportions with uniform values.

**Results.** The multi-task routing gain and the apparent advantage of the monotone constraint obtained from a single training run both fell back to near zero after four replicates, and the across-seed standard deviation was of the same order as the half-width of a single paired interval. Quality-conditioned backbone routing was the only comparison with a consistent sign, with a macro gain of +0.014 that was positive in all four seeds, and this arm also had the smallest training-to-training dispersion among the six. Rewriting the router parameters at inference time barely changed the outputs, which indicates that the routing gain comes from the training trajectory rather than from run-time quality weighting. The shared multi-label head brought a clear calibration cost that arose from a shift of the logit centre relative to the endpoint prevalence, a shift that a single scalar temperature could not correct and that instead increased the error in every seed. A zero-parameter recalibration that reads only the validation-set prevalence reduced the calibration error from 0.117-0.143 to 0.037-0.042, with the improvement appearing in every seed. The sensitivity ranking at fixed specificity depended on the threshold source, because the test-matched operating point and the frozen operating point gave opposite rankings, and the drop was explained by the product of excess specificity and the local ROC slope at that point.

**Conclusions.** In this design, the multi-task routing gain obtained from a single training run does not survive a change of seed and falls back to near zero. Quality-conditioned backbone routing was consistent in direction across four replicates and at the same time reduced the training-to-training dispersion, making it the only reproducible increment among these components. The calibration cost of the shared head took the form of a logit position shift that a single scalar temperature could not correct, whereas aligning the centre endpoint by endpoint almost eliminated it. Sensitivity at a fixed specificity must be reported together with the threshold source and the score shift, because reporting only one number yields the opposite ranking. These conclusions are bounded by the RFMiD label system, the ImageNet surrogate backbones and the four training seeds.

**Keywords.** colour fundus photography, multi-disease screening, image quality routing, training repeatability, partial-label learning, probability calibration, decision curve analysis

---

## 1 Introduction

### 1.1 Background and the specific question

Diabetic retinopathy (DR), glaucoma and age-related macular degeneration (AMD) usually produce no subjective symptoms in their early stages. Colour fundus photography can be acquired in primary care at low cost per shot and high throughput, so it has long served as the entry point for opportunistic screening. Over the past decade, automated reading based on convolutional networks and Transformers has reached near-expert performance on single-disease tasks. Two limitations remain in real screening settings.

The first is image quality. Inadequate pupil dilation, media opacity, exposure deviation and lens contamination all weaken the visible structures. The same camera can produce both sharp and blurred images within a single batch. The second is disease coverage. One acquisition can often answer several questions, whereas a single-output model answers only one. The practical need in primary care is a set of disease-level hints from the same acquisition.

Large-scale retinal pretraining offers a feasible path to the second problem. RETFound performed masked autoencoder pretraining on 1.6 million fundus images and then obtained strong transfer with limited annotation on several downstream tasks [1]. Reti-Pioneer took a different route. It combined three complementary frozen backbones into an ensemble, namely a Swin Transformer, Vision Mamba and RETFound, and introduced image quality and structured metadata at the fusion stage [2]. That system was developed on 107730 fundus images, its internal test AUROC for six endocrine and metabolic diseases ranged from 0.699 to 0.833, and its external validation covered multiple hospitals in China and a multi-ethnic cohort in Singapore.

One ablation from Reti-Pioneer deserves separate mention. The developers reported that adding the quality-aware module improved the AUROC for type 2 diabetes relative both to training on high-quality images only and to training on all-quality images without the quality module [2]. This shows that quality information remains useful at the fusion stage, and that discarding it once at preprocessing loses usable information. The result also leaves an engineering question that can be pursued further. The form in which quality enters the fusion is a question that can be designed and tested independently.

### 1.2 Progress in prior work and three open questions

Reading the Reti-Pioneer paper alongside its public implementation reveals three questions that can be tested separately [2]. None of the three requires retraining a foundation model, so all three can be examined on public data.

The first is the learnability of the quality weights. The public code fixes the three weights for good, usable and poor images at 1, 0.5 and 0 and freezes them during training [3]. Fixed weights are simple and reliable, but their cost is an inability to adapt to the quality distribution of different acquisition devices. The most direct way to make the weights learnable is a linear map from three inputs to one output. That form imposes no order constraint, and during training it is entirely possible to reach a solution in which the poor-quality weight exceeds the good-quality weight. When that happens the model assigns higher fusion weight to inferior images, contrary to clinical intuition. A feasible compromise is to keep learnability while writing the ordering of the quality tiers as a hard constraint.

The second is the organisation of the head. The paper narrative emphasises multi-task screening, yet the public training script loops over diseases and fits one binary head at a time. This is workable on a fully labelled cohort, but on a multi-label public dataset it discards the co-occurrence information between labels. RFMiD annotates multiple signs on the same image, and DR often appears together with drusen. A shared head lets these co-occurrence patterns enter a single set of parameters. Public datasets add another complication, because the label vocabularies of different cohorts overlap only partially and some endpoints are never observed on some samples. Treating unobserved items as negative systematically contaminates the supervision signal.

The third is the basis on which ensemble weights are assigned. Reti-Pioneer aggregates the predictions of the three backbones by weighted soft voting, in which the weights are set by a softmax temperature over the logits and are unrelated to image quality. Different backbones are not equally sensitive to poor acquisition. Swin relies on local windows and ViT on global attention, so their failure modes on blurred images differ. Letting the quality distribution directly determine the backbone weights is a natural hypothesis, and whether it actually brings a gain requires experimental testing.

Beyond the three questions there is a shared methodological issue, and it determines how credible the first three answers are. The ablation gains reported publicly are mostly differences from a single training run. A model with frozen backbones is trained for only a few epochs, so the chance effects of weight initialisation and batch order are enough to make a point estimate swing by an amount of the same order as the effect itself. If only one training run plus a test-set bootstrap interval is reported, the interval describes sampling noise and training noise is entirely absent. The reader cannot tell whether a difference of +0.010 is a property of the design or the luck of one run.

### 1.3 Objectives and contributions

This paper uses RFMiD as an experimental bed, modifies the three components above on the same frozen design, and treats the fourth question as part of the evaluation protocol. The research question can be written in two sentences. When the frozen design is fixed, do the constraint form of quality routing, the sharing mode of the head and the assignment basis of the backbone weights change discrimination, calibration and decision behaviour. Do these changes still exist after the training seed is changed.

To this end we completed the following work. We designed and implemented a monotone bounded quality router that uses softplus and cumulative normalisation to keep the three weights non-decreasing with good quality fixed at 1. We trained eight shared heads with masked binary cross-entropy (masked BCE), so that unobserved labels do not enter the loss. We implemented quality-conditioned backbone routing, which maps the three quality probabilities to a softmax mixture over the three backbones. We built an evaluation protocol that includes validation-based epoch selection, mutually exclusive calibration splits, image-level bootstrap, per-disease calibration error, frozen operating points and decision curves. Each arm was trained independently four times to separate training randomness from test sampling. We performed inference-time interventions that forcibly rewrote the router parameters to separate the source of the gain. At the 95% specificity operating point we decomposed the threshold-transfer drop into excess specificity and the local ROC slope, and checked seed by seed the overall shift of the negative scores.

There are five contributions. First, we placed the three components under the same data and the same protocol, and used four training replicates to attach a stability label to every conclusion, making explicit which differences disappear after a change of seed. Second, we located the source of the gain with inference-time forced rewriting of parameters, and the conclusion is that the gain does not come from run-time quality weighting. Third, we showed that the calibration error of the shared head takes the form of a logit position shift, and we gave a zero-parameter recalibration that reads only the validation-set prevalence, reducing the error by about seventy per cent in every seed of the four multi-task arms. Fourth, at the 95% specificity operating point we decomposed the threshold-transfer drop into excess specificity and the local ROC slope, and used four seeds to show that the drop is mainly determined by the product of these two terms, thereby correcting the opposite ranking obtained from a single training run. This correction incidentally yields a reporting requirement, namely that sensitivity at a fixed operating point must be reported together with the threshold source and the distribution shift.

Fifth, quality-conditioned backbone routing was consistent in sign across the four replicates and at the same time compressed the training-to-training dispersion, with an across-seed standard deviation of 0.0018 that was the smallest among the six arms. A single training run cannot reveal this point, which only becomes visible after replication.

---

## 2 Related Work

### 2.1 Retinal foundation models and multi-disease screening

Self-supervised pretraining on retinal images has advanced markedly over the past three years. RETFound uses a masked autoencoder objective to learn general representations from unlabelled fundus images, and then validated transfer on ophthalmic and systemic disease tasks [1]. Its value lies in reducing the annotation requirement from the hundred-thousand scale to the thousand scale. Reti-Pioneer took the ensemble route, treating several existing foundation models as experts and obtaining complementarity through combination [2]. That system's report shows that the ensemble gain is more stable on external cohorts than on internal testing. The feasibility of heterogeneous model ensembles for multi-disease fundus tasks has also been reported previously [4].

A second line of work on multi-disease detection concerns the label system. Public datasets assign multiple sign labels to the same image, and the labels are highly correlated. Matta et al. compared multi-disease detection under population-independent conditions and noted that single-centre AUROC tends to overestimate transferability when cameras and label systems drift [5]. This caution has a direct implication for the present paper. All numbers reported here are relative comparisons on the same images under the same label system, and extrapolation of their absolute level requires caution.

### 2.2 Image quality assessment and quality-weighted fusion

Automatic assessment of fundus image quality has an established practice. EyeQ divides quality into good, usable and poor tiers and compared classification networks across several colour spaces [6]. Later work introduced the Swin Transformer to this task and improved classification accuracy in the cross-colour-space setting [7]. Another route starts from interpretable indicators and constructs quality scores from vessel visibility, sharpness and illumination [8]. These works address how quality is measured, whereas the present paper addresses how the measurement enters the fusion.

Quality-weighted fusion commonly takes the form of a weighted average or a weighted vote. The weights can be constants or mapped directly from the quality score. When the weights are made learnable, the order constraint is a detail that is easy to overlook. Without the constraint, training may converge to a solution that violates clinical intuition, for example assigning higher weight to poor-quality images. This paper handles the constraint with a monotone bounded parameterisation and uses free linear routing as the control.

### 2.3 Partial-label and multi-label learning

The core difficulty of multi-label learning in medical imaging is incomplete labels. Within the same cohort, some endpoints are observed on only part of the samples, and the labels of the remaining samples are missing, which is different from negative. Three treatments are common. Treating missing as negative is the simplest and systematically contaminates the supervision signal. Discarding samples with missing labels entirely wastes data. A masked loss does not count the missing positions in the gradient and is a compromise. This paper adopts the third and explains its limitation on fully labelled cohorts in the Discussion.

Public fundus cohorts also have the problem of non-overlapping vocabularies. BRSET uses nineteen signs annotated bilingually in Portuguese and English [9], ODIR-5K gives eight diagnostic categories per eye plus one other-abnormality field [10], and both correspond only partially to the forty-six signs of RFMiD. In cross-cohort joint training, an endpoint annotated in one cohort is an unobserved item in the other, and the masked loss is designed precisely for this situation.

### 2.4 Probability calibration and decision curves

The classic diagnosis of calibration divides miscalibration into location and scale [11,12]. Expected calibration error (ECE) approximates the reliability curve with bins and is a commonly used scalar for reporting calibration [13]. Temperature scaling adjusts a single scale parameter and is the lightest post-hoc method [11]. Platt scaling introduces a slope and an intercept [14], and isotonic regression assumes no functional form for the mapping [15]. The calibration review notes that location-type miscalibration requires aligning the centre endpoint by endpoint and cannot be solved by adjusting sharpness [12].

Decision curves convert sensitivity and specificity into net benefit and are used to compare the clinical value of models at different thresholds [16]. In fundus screening this tool has been used to compare the actual benefit of community screening workflows [17]. For reporting standards, TRIPOD+AI requires that discrimination, calibration and the definition of the operating point all be given [18]. The tables in this paper are organised according to this requirement.

### 2.5 Reproducibility of results

The reproducibility of machine learning results has received continuing attention over the past five years. The same code on the same data can change its conclusion when the random seed is changed. Transfer learning with frozen backbones is especially prone to this, because the number of trainable parameters is small, the training is short, and the relative influence of initialisation and batch order is larger. A common remedy is multi-seed replication with the mean and dispersion reported. This paper builds this practice into the ablation protocol and places the across-seed standard deviation side by side with the width of a single paired interval, so that the reader can see which component is larger.

---

## 3 Materials and Methods

### 3.1 Data and cohort

The experiments used the official split of RFMiD. The training set has 1920 images, the validation set 640 and the test set 640, for a total of 3200. Each image corresponds to one fundus acquisition. We retained the eight endpoints whose prevalence supports stable estimation, namely any disease, DR, media opacity, abnormal cup-to-disc ratio, tessellated fundus, drusen, AMD and myopic change [19].

One point that is easy to misread needs clarification. The image identifiers in RFMiD restart from 1 within each subset, so identifier values coincide across the training, validation and test sets. This does not indicate that the same patient is repeated across subsets, because each identifier corresponds to only one image within its own subset. For this reason the unit of bootstrap resampling in this paper is the image, and the intervals are interpreted as image-level sampling uncertainty.

The endpoint prevalences in the test set are as follows. The first four are relatively high, with any disease at 0.791, DR at 0.194, media opacity at 0.162 and abnormal cup-to-disc ratio at 0.142. The last four are relatively low, with tessellated fundus at 0.083, drusen at 0.072, AMD at 0.048 and myopic change at 0.050. The average precision of the low-prevalence endpoints is inherently limited, because their positive cases number only 31 to 53 out of 640 images, and this determines that the reading of average precision later in the paper must be conservative.

### 3.2 Feature extraction and backbone substitution

This paper freezes the encoders and trains the fusion and classification heads on pre-extracted features. The three backbone slots follow the scale of Reti-Pioneer, with 1024 dimensions for the Swin slot, 1024 for the RETFound slot and 384 for the Vision Mamba slot.

The weights actually used differ from the original system, and the reason needs to be stated. The public weights of RETFound require an access application that the analysis environment of this paper could not obtain. The CUDA operators on which Vision Mamba depends are unavailable on the graphics card used in these experiments. The three slots were therefore filled by ImageNet-pretrained Swin Transformer V2-B, ViT-B/16 projected to 1024 dimensions and 384-dimensional ViT-S/16. The features come from the real fundus pixels of RFMiD, extracted image by image in a forward pass and then cached, and are not derived from the labels.

The consequence of this substitution is that absolute performance cannot be compared directly with the Reti-Pioneer report. All AUROC values in this paper should be read as relative benchmarks under the same design, used to compare the behaviour of different components. The provenance of the features is released with the repository as a machine-readable manifest that states the actual weight source and the substitution reason for each slot.

### 3.3 Soft quality vector

This paper did not train a separate EyeQ-style quality classifier and instead computed two proxies directly from the pixels. The first is gradient energy, given by the variance of adjacent pixel differences and reflecting image sharpness. The second is an exposure response of the grey-level mean, in which a Gaussian kernel maps the deviation of brightness from the median to the range 0 to 1, reflecting over- and under-exposure. The two quantities are weighted 0.65 and 0.35 into a combined score, then mapped piecewise linearly to the probabilities of the good, usable and poor tiers, and finally normalised.

This design is an explicit compromise of the paper. The agreement between the proxies and expert grading has not been systematically validated, so the quality-stratified results can be used only for mechanism checks and not for conclusions about clinical quality control. Section 5.7 explains the practical impact of this limitation.

The soft quality distribution of the test set is as follows. Assigning each image to the tier of its maximum probability gives 9 good, 546 usable and 85 poor images. The means of the three probability components are 0.077, 0.740 and 0.183 respectively. The good-quality sample is too small to support stable stratified estimation, and this is addressed separately later.

### 3.4 Monotone bounded quality routing

Let the quality probability vector be \(q=(q_{\mathrm{good}},q_{\mathrm{usable}},q_{\mathrm{bad}})\), whose three components are non-negative and sum to 1. Fixed routing uses the constant weights \(w=(1,0.5,0)\), and the fusion scalar is \(s=q^{\top}w\). This is the baseline of the public implementation.

Free linear routing writes the scalar as \(s=a^{\top}q+b\), where \(a\in\mathbb{R}^{3}\) and \(b\) are both learnable. It imposes no order constraint.

Monotone routing introduces learnable increments \(\delta\in\mathbb{R}^{3}\) and constructs the weights according to equations (1), (2) and (3).

\[
u_i=\mathrm{softplus}(\delta_i)+\varepsilon,\qquad i=1,2,3 \tag{1}
\]

\[
c_i=\sum_{j=1}^{i}u_j \tag{2}
\]

\[
w_i=\frac{c_i}{c_3} \tag{3}
\]

Here \(\varepsilon=10^{-6}\) avoids division by zero. Because softplus is strictly positive, the cumulative sums are strictly increasing, so \(0<w_1<w_2<w_3=1\). After alignment in the order poor, usable, good, the poor-quality weight is the smallest and the good-quality weight is fixed at 1. The initial value of \(\delta\) is chosen so that \(w\) is close to \((10^{-4},0.5,1)\), which differs little from the fixed baseline, allowing training to start smoothly.

The cost of this design is limited expressiveness. The three weights have only two degrees of freedom, because normalisation fixes the maximum. In exchange, no training trajectory can produce an order reversal. Section 4.5 uses free linear routing as the control and directly tests the causal role of this constraint with inference-time forced rewriting of the parameters.

### 3.5 Masked binary cross-entropy loss

The shared head outputs \(K\) logits. For the \(k\)-th endpoint, if the label \(y_k\) of a sample has been observed it enters the loss, and if it is missing it does not. The loss is written as equation (4).

\[
\mathcal{L}=-\frac{1}{\sum_{k=1}^{K}m_k}\sum_{k=1}^{K}m_k\left[y_k\log\sigma(z_k)+(1-y_k)\log(1-\sigma(z_k))\right] \tag{4}
\]

Here \(m_k\in\{0,1\}\) is the observation indicator, \(\sigma\) is the sigmoid and \(z_k\) is the \(k\)-th logit. The denominator is the sum of the observation indicators, so samples with many missing labels are not systematically down-weighted.

In the RFMiD subset of this paper all eight endpoints are annotated on every sample, so the mask does not change the numerical value of the loss in these experiments. It is kept in the code so that the same training pipeline can connect directly to cohorts with incomplete label vocabularies. This design cannot be demonstrated experimentally with a single cohort, and Section 5.7 lists it as a limitation.

### 3.6 Quality-conditioned backbone routing

When enabled, a two-layer perceptron maps the quality vector to softmax weights over the three backbones, and the final logit is computed according to equation (5).

\[
z=\sum_{h=1}^{3}\alpha_h(q)\,z^{(h)},\qquad \alpha(q)=\mathrm{softmax}\left(W_2\,\mathrm{SELU}(W_1q+b_1)+b_2\right) \tag{5}
\]

Here \(z^{(h)}\) is the logit of the \(h\)-th backbone head. E5 enables this module on top of E3. It acts on a different level from monotone routing. Monotone routing adjusts the quality fusion scalar within a single backbone, whereas backbone routing adjusts the mixing proportions between backbones. The two share no parameters.

### 3.7 Experimental arms and training settings

The configurations of the six experimental arms are given in Table 1. E0 and E1 are single-task arms that train only the DR head, used to align with the public-code baseline. E2 to E5 are eight-head shared arms.

**Table 1** Experimental arm configurations. Training conditions are identical except for the differences noted.

| Arm | Quality routing | Head structure | Backbone routing | Question tested |
|---|---|---|---|---|
| E0 | fixed 1/0.5/0 | single head | none | public-code baseline |
| E1 | monotone bounded | single head | none | routing gain in the single-task setting |
| E2 | fixed 1/0.5/0 | eight-head shared, masked loss | none | effect of multi-task itself |
| E3 | monotone bounded | eight-head shared, masked loss | none | combination of the two components |
| E4 | free linear | eight-head shared, masked loss | none | whether the monotone constraint is necessary |
| E5 | monotone bounded | eight-head shared, masked loss | quality-conditioned softmax | backbone-level reallocation |

The training settings were a learning rate of \(1\times10^{-4}\), weight decay of 0.01, batch size 64 and frozen backbones. E0 to E3 and E5 were trained for 15 epochs, and E4 for 23 epochs because of its additional routing parameters. Class imbalance was handled with positive-sample weighting. The method information flow is shown in Figure 1.

![Figure 1](fig1_architecture.png)

**Figure 1** Method information flow. The left side shows the features of the three frozen backbones, the middle the monotone quality fusion and the shared multi-label head, and the right the calibration and decision-curve evaluation. The orange part is the quality-conditioned backbone routing added in E5.

The reported epoch was selected by validation macro-averaged AUROC (macro AUROC), and the selection results for the six arms are given in Table 2. This rule makes the reported performance consistent with the model selection actually performed. As a sensitivity reference, when epoch 9 is taken uniformly for all arms, the validation macro AUROC values of the six arms are 0.941, 0.915, 0.876, 0.882, 0.878 and 0.885 in order. This set of values gives exactly the same between-arm ranking as the selected epochs.

**Table 2** Selection of the reported epoch. Validation macro AUROC is the sole selection criterion.

| Arm | Epochs trained | Selected epoch | Validation macro AUROC at that epoch |
|---|---|---|---|
| E0 | 15 | 12 | 0.944 |
| E1 | 15 | 14 | 0.922 |
| E2 | 15 | 15 | 0.881 |
| E3 | 15 | 15 | 0.891 |
| E4 | 23 | 18 | 0.887 |
| E5 | 15 | 15 | 0.898 |

A methodological tension must be acknowledged here. Selecting the epoch on the validation set and then reporting performance on an independent test set is standard practice. However, the six arms each select their epoch independently, which amounts to giving each arm one chance to pick a favourable epoch, and this is not strictly equivalent to a comparison at a fixed epoch. Section 5.7 states this limitation clearly.

### 3.8 Training replication protocol

The main result trains each arm only once, and the paired interval reflects only test-set sampling noise. To separate training randomness from this noise, this paper added three further training runs for each of the six arms, with random seeds 43, 44 and 45, and the seed 42 of the main result as the first.

The protocol fixed four things. The data split and the calibration split were unchanged. Only `split.torch_seed` was changed, which controls both weight initialisation and batch order. The reported epoch was still selected by validation macro AUROC, under a rule identical to the main result. Test-set per-sample predictions were collected uniformly after training finished, landing on the same batch of images as the main result. The four training runs obtained in this way form a balanced design that can be paired by seed and can also be used to compare dispersion between arms.

Two points need to be stated at the methods level. The four training runs share the same test set, so the seed-level mean and standard deviation describe training randomness and are independent of test-sampling noise. The number of seeds is four, and the sampling error of the standard deviation itself is not small, so this paper reports only point estimates, ranges and sign consistency, and does not perform significance tests with the seed as the unit.

### 3.9 Evaluation metrics, calibration and operating points

Discrimination was measured with AUROC and average precision (AP), and probability quality was additionally measured with the Brier score [20]. The macro average for a multi-task arm is the arithmetic mean over the eight endpoints, and the macro average for a single-task arm is the value of that endpoint. Values under the two conventions cannot be placed side by side directly, and Section 4.2 addresses this specifically. To provide an axis on which all six arms are comparable, this paper also compares the arms separately on DR, the only endpoint present in all six.

Calibration was measured with ECE, computed according to equation (6), with ten equal-width bins and empty bins skipped.

\[
\mathrm{ECE}=\sum_{m=1}^{M}\dfrac{|B_m|}{n}\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right| \tag{6}
\]

Here \(B_m\) is the \(m\)-th bin and \(n\) is the number of samples. This paper reports both the mean per-disease ECE, computed separately for each endpoint and then arithmetically averaged, and the overall error after pooling the samples of all endpoints. The former is more sensitive to low-prevalence endpoints and the latter is dominated by high-prevalence endpoints, and reporting both avoids a single number hiding the structure.

Temperature scaling was fitted on 64 images carved out from within the validation set, disjoint from the training set, the remaining validation images and the test set. As controls, this paper additionally fitted once on all 640 validation images and once endpoint by endpoint.

This paper compares four post-hoc corrections, all of which only read or fit on the validation set. The first is temperature, with one parameter. The second is prevalence shift (zero-parameter), which translates the logit according to equation (7) and reads the parameter directly from the validation-set prevalence, with no free parameter.

\[
z'=z+\log\dfrac{\pi_{\mathrm{val}}}{1-\pi_{\mathrm{val}}} \tag{7}
\]

The third is a fitted shift with only one translation amount, whose parameter is obtained by minimising binary cross-entropy on the validation set. The fourth is Platt scaling, which gives a slope and an intercept according to equation (8).

\[
p=\sigma\left(a\,z+b\right) \tag{8}
\]

Decision curves use net benefit, computed according to equation (9), with the threshold range taken as 0.05 to 0.50.

\[
\mathrm{NB}=\dfrac{\mathrm{TP}}{n}-\dfrac{\mathrm{FP}}{n}\cdot\dfrac{p_t}{1-p_t} \tag{9}
\]

There are two classes of operating point. The Youden index maximises the sum of sensitivity and specificity [21]. The 95% specificity operating point takes the highest sensitivity that satisfies the specificity lower bound. Both classes are determined on the 576 validation images, the threshold is frozen and then applied to the test set, and the result of the test-matched operating point (upper bound) is additionally given, that is, matching the threshold on the test set after the fact, as the upper bound of any threshold rule.

The high-specificity operating point is accompanied by four further diagnostic quantities, used to explain the threshold-transfer drop (hereafter the drop). The first is excess specificity, defined as the specificity actually achieved by the frozen threshold on the test set minus 0.95. It measures how far the threshold landing point deviates from the target. The second is the local ROC slope, taken on the test-set ROC as the difference quotient of sensitivity against specificity within the specificity interval 0.93 to 0.97. The third is the low-FPR partial AUC (pAUC, McClish-standardized), which standardises the area under the curve with false-positive rate not exceeding 0.10 in the McClish manner, taking 0.5 for a random classifier and 1.0 for a perfect classifier [22]. The fourth is the shift of the negative scores, taken as the mean prediction on the test-set negative samples minus the mean prediction on the validation-set negative samples. The first three are computed seed by seed and reported as the mean and standard deviation over the four seeds. The shift is additionally checked once by translating the validation negative distribution as a whole by that shift and re-truncating, comparing the expected specificity with the measured specificity. The correspondence between the drop and excess specificity is given as the Pearson correlation coefficient over the 24 training runs combined.

### 3.10 Statistical inference

Bootstrap intervals used image-level resampling with 1000 replicates [23]. Paired comparisons computed the AUROC difference between two arms on the same batch of resampling indices, so the resulting difference interval reflects the paired structure. Subtracting two independent intervals would overestimate the variance. DeLong intervals were computed with the structural components method, and in the multi-label case the macro average of the per-endpoint finite intervals was taken [24].

The seed-level analysis uses a separate set of quantities. For each arm the mean, standard deviation and range of the macro AUROC over the four training runs are reported. For each design comparison the seed-by-seed difference and the number of times the sign is positive are reported. To illustrate the size of training noise relative to test noise, this paper divides the across-seed standard deviation by the half-width of a single paired interval to obtain a ratio. A ratio close to or exceeding 1 indicates that a single interval markedly underestimates the total uncertainty.

This paper did not apply a multiple-comparison correction. There are four groups of paired comparisons in the whole paper, each determined by one pre-specified design question, and the set of ingredients selected is very limited. Results whose interval lower bound is close to zero are phrased as boundary evidence rather than as definite conclusions. To avoid the macro average being driven by a single endpoint, a leave-one-endpoint-out robustness check was additionally performed, see Section 4.3.

### 3.11 Software and reproduction

The implementation is based on PyTorch 2.7. Feature extraction and training were completed on a single machine with a single graphics card. All scripts, configurations, metrics and plotting code are in the public repository. The reproduction path has four steps, first building the feature cache, then training the six arms in turn, then adding the three seed replicates, and finally summarising the statistics and generating the figures. Random seeds, split files and checkpoints are released with the repository.

---

## 4 Results

### 4.1 Discrimination performance and component comparisons

This section first presents the cohort and quality distribution, and then compares the discrimination performance and component effects of the six arms. Figure 1 has already given the overall information flow of the method. Figure 2 gives examples of RFMiD real fundus images stratified by soft quality, with three rows for good, usable and poor and three examples per row, the images taken from real pixels without enhancement. Figure 3 gives the soft quality tier counts of the test set.

![Figure 2](fig5_fundus_quality_embed.jpg)

**Figure 2** Examples of RFMiD real fundus images stratified by soft quality. The three rows are good, usable and poor in order, with three examples per row. The images are taken from real pixels without enhancement.

![Figure 3](fig6b_quality_pie.png)

**Figure 3** Soft quality tier counts of the test set. Good 9, usable 546, poor 85.

The usable tier accounts for the great majority, the poor tier is next and the good tier is very small. This distribution is itself worth noting. RFMiD was acquired on multiple cameras from different source hospitals and deliberately retained imperfect acquisitions, close to the reality of community screening. The cost is that the good-quality tier cannot support an independent estimate on this data, so Section 4.5 can only compare the usable and poor tiers.

The main results are as follows. Table 3 gives the main metrics of the six experimental arms on the held-out test set. Figure 4 presents the same results as a bar chart, with error bars as image-level bootstrap 95% intervals.

**Table 3** Main metrics on the RFMiD test set. Intervals are image-level bootstrap 95% intervals with 1000 resamples. The calibration columns are the raw scores before temperature scaling, and the scaled values are given in Section 4.3.

| Arm | Macro AUROC | Bootstrap interval | DeLong interval | DR AUROC | Macro AP | Mean per-disease ECE | Brier |
|---|---|---|---|---|---|---|---|
| E0 | 0.932 | 0.908 to 0.953 | 0.908 to 0.956 | 0.932 | 0.801 | 0.031 | 0.075 |
| E1 | 0.934 | 0.912 to 0.952 | 0.912 to 0.955 | 0.934 | 0.779 | 0.024 | 0.079 |
| E2 | 0.896 | 0.881 to 0.910 | 0.863 to 0.928 | 0.926 | 0.620 | 0.136 | 0.098 |
| E3 | 0.906 | 0.890 to 0.919 | 0.872 to 0.940 | 0.934 | 0.658 | 0.149 | 0.101 |
| E4 | 0.898 | 0.882 to 0.912 | 0.865 to 0.930 | 0.931 | 0.627 | 0.123 | 0.097 |
| E5 | 0.916 | 0.903 to 0.928 | 0.888 to 0.944 | 0.937 | 0.661 | 0.122 | 0.087 |

The macro average of the single-task arms is markedly higher than that of the multi-task arms. This difference comes entirely from the different endpoint sets. E0 and E1 have only the DR endpoint, so their macro average is the AUROC of that endpoint. The macro averages of E2 to E5 also count low-prevalence endpoints such as drusen and myopic change, giving a larger denominator. Placing the 0.932 of E0 next to the 0.906 of E3 is meaningless, because the correct comparison occurs within the same endpoint set.

On the same endpoint the multi-task arms are not at a disadvantage. In the DR column, E3 is 0.934 and E5 is 0.937, both higher than the 0.932 of E0. The shared head did not sacrifice the main endpoint, and the drop in the macro average comes from the newly added low-prevalence endpoints. This point is confirmed once more in the per-endpoint analysis later.

![Figure 4](fig2_ablation_bars.png)

**Figure 4** Macro AUROC and DR AUROC of the six experimental arms on the test set. Error bars are image-level bootstrap 95% intervals, attached only to the macro average.

We now turn to paired comparisons and endpoint robustness. Reading only point estimates invites over-interpretation. Table 4 and Figure 5 give four groups of paired differences, all computed on the same batch of resampling indices.

**Table 4** Paired AUROC differences. Intervals are paired bootstrap 95% intervals on the same batch of resampling indices with 1000 resamples.

| Comparison | Endpoint set | Difference | 95% interval | Proportion with difference greater than zero |
|---|---|---|---|---|
| E1 minus E0 | DR | +0.001 | −0.017 to +0.020 | 0.556 |
| E3 minus E2 | macro | +0.010 | −0.001 to +0.021 | 0.961 |
| E3 minus E2 | DR | +0.008 | −0.001 to +0.017 | 0.959 |
| E4 minus E3 | macro | −0.008 | −0.020 to +0.003 | 0.069 |
| E5 minus E3 | macro | +0.010 | +0.000 to +0.021 | 0.975 |
| E5 minus E3 | DR | +0.004 | −0.010 to +0.018 | 0.719 |

The first group is the closest to zero and most needs to be presented faithfully. In the single-task setting, replacing the fixed weights with monotone routing raised the DR AUROC from 0.932 to 0.934, the paired interval crosses from negative to positive, and the proportion with difference greater than zero is 0.556, indistinguishable from chance. On 640 test images this gain cannot be distinguished from zero.

The same comparison is insensitive to checkpoint choice in sign, but sensitive in magnitude. If both arms uniformly take epoch 9, E0 is 0.925 and E1 is 0.931, giving a difference of +0.005. After switching to the epochs selected on the validation set, E0 rises to 0.932 and E1 to 0.934, and the difference narrows to +0.001. The baseline moved by more than the gap between the two arms, and the sign did not flip. Because point estimates on a small sample are this sensitive to epoch choice, this paper writes the epoch rule into the Methods and lists it as a limitation in Section 5.7.

The second and fifth groups give evidence in a consistent direction. In the multi-task setting, the macro difference of monotone routing relative to fixed weights is +0.010 with interval lower bound −0.001 and proportion 0.961. After adding backbone routing the difference is +0.010 with interval lower bound +0.00005 and proportion 0.975. Both groups are boundary evidence and can be written as directionally consistent with the interval lower bound close to zero, but not as superior.

The third group is the most direct methodological evidence. Replacing monotone routing with free linear routing lowered the macro AUROC from 0.906 to 0.898, with a difference of −0.008, interval upper bound +0.003 and proportion only 0.069. In other words, after removing the order constraint, 93% of the resamples showed a performance decrease.

![Figure 5](fig10_paired_delta.png)

**Figure 5** Forest plot of paired AUROC differences and resampling distributions. The left panel shows point estimates and 95% intervals, the vertical dashed line is zero, green marks intervals that exclude zero and grey marks intervals that cross zero. The right panel shows the density of the differences over 1000 paired resamples, with the part below zero shaded.

The right column of Figure 5 replaces the point estimate with a distribution. E1 minus E0 has 44.4% of resamples below zero, nearly symmetric. E3 minus E2 has only 3.9% and E5 minus E3 only 2.5%, with almost all their mass above zero. E4 minus E3 has 93.1% below zero. Whether the interval crosses zero and the binary judgement differ by only a little, yet the mass distribution separates the strength of these three groups of evidence very clearly.

The macro average compresses the eight endpoints into one number, and a single endpoint may support the entire difference. Table 5 and Figure 6 give the results after leaving out one endpoint at a time.

**Table 5** Macro differences after leaving out one endpoint at a time. One endpoint is removed each time and the arithmetic mean is retaken over the remaining seven.

| Comparison | Full-endpoint difference | Minimum difference after leave-one-out | Maximum difference after leave-one-out | Sign preserved |
|---|---|---|---|---|
| E3 minus E2 | +0.010 | +0.004 | +0.015 | yes |
| E4 minus E3 | −0.008 | −0.014 | −0.003 | yes |
| E5 minus E3 | +0.010 | +0.003 | +0.015 | yes |

The sign of all three comparisons was unchanged across the eight leave-one-out steps, with the magnitude swinging between 0.003 and 0.015. The difference of E3 minus E2 fell to +0.004 after removing abnormal cup-to-disc ratio, because the gain of E3 relative to E2 on that endpoint is the largest, at +0.053. E5 minus E3 fell to +0.003 after removing AMD, on which the gain of E5 is +0.060. In other words, the sign of the macro difference does not depend on any single endpoint, but the magnitude does depend on the endpoint composition. This layer of checking should be reported together with the macro average.

![Figure 6](fig17_endpoint_delta.png)

**Figure 6** Per-endpoint paired differences of the three design comparisons. Points are the differences, horizontal lines are 95% bootstrap intervals, and green marks intervals that exclude zero.

Per endpoint, the gain of E3 relative to E2 is concentrated in abnormal cup-to-disc ratio and drusen, at +0.053 and +0.041 respectively. The decrease of E4 relative to E3 is concentrated in abnormal cup-to-disc ratio, at −0.042. The gain of E5 relative to E3 is concentrated in any disease and AMD, at +0.018 and +0.060 respectively, and neither interval contains zero. The direction of action of the same design change is not consistent across endpoints, which is information the macro average cannot express.

### 4.2 Training repeatability and seed stability

This section uses four training seeds to separate training randomness from test sampling. The intervals of the previous section describe only test-set resampling. Where the result lands when the same arm is retrained with a different seed, those intervals cannot answer. This section redoes the six arms with four seeds, 24 training runs in total, with all other conditions unchanged.

Table 6 gives the macro AUROC of each arm over the four training runs. The left column of Figure 7 plots each seed as a point, and the right column gives the seed-by-seed differences of the four design comparisons.

**Table 6** Stability across four training runs. Each arm was trained once with each of seeds 42, 43, 44 and 45, and the reported epoch was selected on the validation set. The standard deviation is computed as a sample quantity.

| Arm | Mean | SD | Min | Max | Runs |
|---|---|---|---|---|---|
| E0 | 0.938 | 0.0055 | 0.932 | 0.943 | 4 |
| E1 | 0.934 | 0.0085 | 0.923 | 0.942 | 4 |
| E2 | 0.901 | 0.0056 | 0.896 | 0.909 | 4 |
| E3 | 0.904 | 0.0067 | 0.897 | 0.912 | 4 |
| E4 | 0.902 | 0.0051 | 0.898 | 0.909 | 4 |
| E5 | 0.917 | 0.0018 | 0.916 | 0.919 | 4 |

The first column agrees with the single-run results of Table 3, because seed 42 is the main result. The landing points of the other three runs show that a single result has limited representativeness. The four results of E1 range from 0.923 to 0.942, a span of 0.020, wider than the paired interval of E1 minus E0 in Table 4. The span of E3 is 0.015 and that of E2 is 0.013. In other words, the variation brought by changing the random seed is of the same order as the difference measured between two arms in a single training run.

E5 is the only exception. Its four results fall between 0.916 and 0.919, a span of 0.004 and a standard deviation of 0.0018, about one third to one quarter of the other five arms. This arm adds a two-layer perceptron and the mixing weights of three backbones, so it has more parameters and should by common reasoning be less stable. The measured result is the opposite, and we return to this point later. Table 7 places the seed-by-seed differences of the four design comparisons side by side.

**Table 7** Paired differences across four training runs. The difference is computed independently for each seed, the mean is the arithmetic average of the four runs and the standard deviation is computed as a sample quantity. The positive count is how many of the four differences are positive.

| Comparison | Mean | SD | Positive/total |
|---|---|---|---|
| E1 minus E0 | −0.004 | 0.0061 | 1/4 |
| E3 minus E2 | +0.002 | 0.0057 | 2/4 |
| E4 minus E3 | −0.002 | 0.0049 | 2/4 |
| E5 minus E3 | +0.014 | 0.0085 | 4/4 |

Table 7 is the most important table of this section, because it changes the conclusions of the first three comparisons.

E3 minus E2 is +0.010 in the main result, and after four replicates the mean falls to +0.002, positive only twice. Seed by seed, seed 42 is +0.010, seed 43 is −0.001, seed 44 is −0.003 and seed 45 is +0.003. Seed 42 is the main result and happens to land at the upper end of the distribution. The reason the single-run interval of −0.001 to +0.021 appeared to support a gain is that it treated this one landing point as the expected value. After three more seeds, this difference swings around zero.

E4 minus E3 is −0.008 in the main result, and after four replicates the mean is −0.002, positive twice. This evidence was originally taken as direct proof that the monotone constraint is necessary, and now it can only show that the constraint helped in the seed-42 run. On seeds 43 and 44, free linear routing was instead slightly better.

E1 minus E0 already could not be distinguished from zero in the main result, and after four replicates the mean is −0.004, positive once. This group never supported a gain from beginning to end.

E5 minus E3 is the only comparison with a consistent sign. The four differences are +0.010, +0.022, +0.019 and +0.003, all positive, with mean +0.014 and standard deviation 0.0085. There is no exception in direction across the four seeds, which is more persuasive than a single interval.

![Figure 7](fig19_seed_replication.png)

**Figure 7** Stability under four training replicates. The left panel shows the macro AUROC of each arm over the four training runs, with one point per seed and the across-seed standard deviation labelled on the bars. The right panel shows the seed-by-seed differences of the four design comparisons, with horizontal segments as the four-run range, diamonds as the mean and the vertical dashed line as zero.

The right column of Figure 7 draws the sign question clearly. Three horizontal lines cross the zero line, and only the line for E5 minus E3 lies entirely to the right of zero.

The difference in dispersion also deserves separate quantification. The half-width of a single paired interval is 0.011 and the across-seed standard deviation is 0.0057, the former about twice the latter. If the two are regarded as independent components, a single interval covers only part of the total uncertainty. Table 8 gives this ratio for the four comparisons.

**Table 8** Relative size of training noise and test noise. The across-seed standard deviation is taken from Table 7 and the single paired-interval half-width from Table 4. A ratio greater than 1 indicates that a single interval underestimates the total uncertainty.

| Comparison | Across-seed SD | Single-interval half-width | Ratio |
|---|---|---|---|
| E1 minus E0 | 0.0061 | 0.019 | 0.32 |
| E3 minus E2 | 0.0057 | 0.011 | 0.52 |
| E4 minus E3 | 0.0049 | 0.011 | 0.45 |
| E5 minus E3 | 0.0085 | 0.011 | 0.77 |

The four ratios all lie between 0.32 and 0.77. These numbers share one meaning. The across-seed standard deviation and the half-width of a single interval are of the same order, and after adding the two together the true difference interval is wider than Table 4 reports. E5 minus E3 has the highest ratio at 0.80, indicating that the seed fluctuation of this group is relatively the largest. Although its sign is stable, its magnitude is not precise, with the four-run range from +0.003 to +0.022.

### 4.3 Calibration and post-hoc correction

This section turns to probability calibration, first quantifying the calibration cost of the shared head, then tracing the source layer by layer and comparing the tiers of post-hoc correction. Table 9 gives the results across the four seeds.

**Table 9** Four-run results for DR AUROC. This is the only endpoint shared by all six arms.

| Arm | Mean | SD | Min | Max | Mean difference relative to E0 |
|---|---|---|---|---|---|
| E0 | 0.938 | 0.0055 | 0.932 | 0.943 | — |
| E1 | 0.934 | 0.0085 | 0.923 | 0.942 | −0.004 |
| E2 | 0.931 | 0.0044 | 0.926 | 0.936 | −0.007 |
| E3 | 0.928 | 0.0066 | 0.919 | 0.934 | −0.010 |
| E4 | 0.932 | 0.0026 | 0.930 | 0.935 | −0.006 |
| E5 | 0.941 | 0.0032 | 0.938 | 0.945 | +0.003 |

This table is read differently from the macro average. On the common endpoint, E0 and E5 are tied highest, and E2, E3 and E4 among the four multi-task arms are all slightly below the single-task baseline. The cost of the shared head is visible in this column, with a magnitude of 0.006 to 0.010, in the same direction as their disadvantage on the macro average.

E5 is the exception. It made up the cost of the shared head, with a mean of 0.941 slightly above the 0.938 of E0 and a four-run range of 0.938 to 0.945. The difference of E5 relative to E3 on the common endpoint is +0.013, positive in all four runs, with a seed-level interval of +0.001 to +0.025. Here +0.013 is the single-endpoint convention, whereas the macro +0.014 is the arithmetic mean over the eight endpoints, and the two conventions differ so the values should not be used interchangeably. This group and the macro +0.014 corroborate each other, indicating that the gain of backbone routing is not supported by some low-prevalence endpoint.

The dispersion also holds on the common endpoint. The standard deviation of E5, 0.0032, is the smallest among the six arms, with E0 at 0.0055 and E3 at 0.0066. Comparing the variances of E3 and E5 with the Brown-Forsythe test gives a P value of 0.38, and with only four seeds this test has very low power and can serve only as a descriptive reference. What can be stated with certainty is the range. The four-run span of E5 is 0.008, and the other five arms span 0.011 to 0.020.

Per-endpoint discrimination further refines the comparison above. Table 10 gives the discrimination and calibration of E5 on the eight endpoints, and Figure 8 gives the corresponding ROC curves.

**Table 10** Per-endpoint performance of E5 on the test set. Prevalence is the actual test-set proportion, and intervals are image-level bootstrap 95% intervals.

| Endpoint | AUROC | 95% interval | AP | ECE | Brier | Prevalence |
|---|---|---|---|---|---|---|
| any disease | 0.964 | 0.948 to 0.978 | 0.990 | 0.196 | 0.118 | 0.791 |
| DR | 0.937 | 0.912 to 0.960 | 0.820 | 0.124 | 0.093 | 0.194 |
| media opacity | 0.959 | 0.935 to 0.978 | 0.882 | 0.119 | 0.082 | 0.162 |
| abnormal cup-to-disc ratio | 0.791 | 0.746 to 0.839 | 0.466 | 0.113 | 0.124 | 0.142 |
| tessellated fundus | 0.932 | 0.909 to 0.953 | 0.481 | 0.110 | 0.083 | 0.083 |
| drusen | 0.800 | 0.740 to 0.857 | 0.257 | 0.217 | 0.132 | 0.072 |
| AMD | 0.954 | 0.924 to 0.980 | 0.533 | 0.064 | 0.044 | 0.048 |
| myopic change | 0.990 | 0.982 to 0.996 | 0.856 | 0.033 | 0.023 | 0.050 |
| macro average | 0.916 | — | 0.661 | 0.122 | 0.087 | — |

Discrimination and average precision diverge markedly across endpoints. Myopic change and AMD both have AUROC above 0.95, yet their average precision differs greatly, at 0.856 and 0.533 respectively. Both have prevalence near 0.05, with only 32 and 31 positive cases respectively, and under such sparse conditions average precision is very sensitive to the score distribution, so that a single high-scoring positive can pull it up noticeably.

Abnormal cup-to-disc ratio and drusen have AUROC of 0.79 to 0.80, the two hardest of the eight endpoints. Both depend on fine boundary structures, and the disc boundary and the drusen edges are largely lost at a 224-pixel input. The ImageNet surrogate backbones have never seen fundus images, which further amplifies this loss.

The calibration error varies in the same direction as prevalence, and the cause lies in the position of the logit centre, so attributing it purely to overconfidence is not accurate. Any disease has the most positive samples and an error of 0.196, the highest of the eight endpoints. Myopic change has the fewest and an error of 0.033, the lowest. Section 4.3 will show that this ranking corresponds to the position difference between the logit centre and the endpoint logit prevalence, and the overall sharpness of the scores themselves cannot explain this ranking.

![Figure 8](fig8_roc_curves.png)

**Figure 8** ROC curves of E5 on the eight endpoints on the test set. AUROC values are in parentheses.

The calibration cost is the most direct manifestation of the shared head. Table 11 summarises the calibration metrics by experimental arm. The temperature was fitted on the 64 calibration images of each arm, which were carved out from the validation set and do not overlap the training, validation or test sets.

**Table 11** Calibration metrics. Mean per-disease ECE is the arithmetic mean of the eight endpoint ECE values, and overall ECE is the single value after pooling the samples of all endpoints. The temperature was fitted on the 64 calibration images.

| Arm | Fitted temperature | Calibration-set ECE before | Calibration-set ECE after | Test mean ECE before | Test mean ECE after | Worst-endpoint ECE | Brier before | Brier after |
|---|---|---|---|---|---|---|---|---|
| E0 | 1.099 | 0.090 | 0.104 | 0.031 | 0.035 | 0.031 | 0.075 | 0.075 |
| E1 | 1.325 | 0.086 | 0.088 | 0.024 | 0.030 | 0.024 | 0.079 | 0.079 |
| E2 | 1.216 | 0.122 | 0.134 | 0.136 | 0.152 | 0.239 | 0.098 | 0.099 |
| E3 | 1.261 | 0.133 | 0.148 | 0.149 | 0.168 | 0.275 | 0.101 | 0.103 |
| E4 | 1.382 | 0.112 | 0.130 | 0.122 | 0.147 | 0.236 | 0.097 | 0.098 |
| E5 | 1.132 | 0.105 | 0.112 | 0.122 | 0.132 | 0.217 | 0.087 | 0.088 |

The single-task arms are markedly better calibrated than the multi-task arms. The mean per-disease error of E0 is 0.031 and that of E1 is 0.024. The multi-task arms rise to 0.122 to 0.149, with the worst-endpoint error between 0.217 and 0.275. The Brier score shows the same grouping, with the single-task arms at 0.075 to 0.079 and the multi-task arms at 0.087 to 0.101.

Temperature scaling did not work in this table. The temperatures fitted for the six arms are all greater than 1, between 1.099 and 1.382, in the direction of compressing the scores towards the middle. After this compression, the mean error on the test set rose without exception, by amounts from 0.004 to 0.024. The Brier score changed very little, by at most about 0.002. The error on the calibration set likewise worsened after scaling.

This result needs to be treated with care because it has two layers of meaning. At the methods level, temperature has only one degree of freedom and can only correct the overall sharpness of the scores. The problem of the multi-task arms is not sharpness but that the same set of fused features is shared by eight endpoints whose prevalences differ by an order of magnitude, and the deviation directions of the endpoints differ. One scalar cannot flatten eight directions at once. At the estimation level, 64 calibration images used to fit one parameter are too thin a sample, and the fitted temperature itself carries considerable variance.

The two layers can be tested separately. Table 12 places three conventions of temperature fitting side by side, namely the 64 calibration images, the 576 validation images and endpoint-by-endpoint fitting. A final column is added that fits the per-endpoint temperature directly on the test labels, which uses the test answers and can serve only as an upper bound.

**Table 12** Comparison of temperature-fitting conventions. The calibration column uses the 64 independent calibration images, the validation column the 576 validation images, and the per-endpoint column fits one temperature per endpoint on the same 576 images. The upper-bound column fits per-endpoint temperatures on the test labels and serves only as a reference. Values are the arithmetic mean of the eight endpoint ECE values.

| Arm | Raw | Calibration-column fit | Validation-column fit | Validation per-endpoint | Upper-bound per-endpoint |
|---|---|---|---|---|---|
| E0 | 0.031 | 0.035 | 0.028 | 0.028 | 0.030 |
| E1 | 0.024 | 0.030 | 0.033 | 0.033 | 0.029 |
| E2 | 0.136 | 0.152 | 0.141 | 0.142 | 0.133 |
| E3 | 0.149 | 0.168 | 0.155 | 0.154 | 0.143 |
| E4 | 0.122 | 0.147 | 0.138 | 0.134 | 0.126 |
| E5 | 0.122 | 0.132 | 0.124 | 0.124 | 0.117 |

Table 12 is read somewhat differently from Table 11, and the difference is itself informative. Expanding the fitting sample from 64 to 576 images lowered the error of the multi-task arms by 0.008 to 0.013. The single-task arms diverged, with E0 returning from 0.035 to 0.028 and E1 rising from 0.030 to 0.033. This shows that the temperature on the 64 calibration images was already unstable, and after enlarging the sample the values of some arms change, but the direction of the change is not consistent and the magnitude is not enough to flip the conclusion.

The key column is the upper bound. Fitting per endpoint and on the test labels is already the best that temperature can do. The upper bound of the multi-task arms is 0.117 to 0.143, and the change relative to the raw values falls between −0.004 and +0.006. Giving each endpoint its own temperature still leaves the error near 0.12. This upper bound rules out the sharpness explanation completely. The source of the error does not lie in the scale, and neither one temperature nor eight temperatures can reach it.

One more detail is worth noting. E1 worsened under all three fitting tiers, and its upper bound is only 0.029, slightly above the raw 0.024. The raw scores of E0 were already the flattest among the six arms, so any scaling only pushes it towards worse. This is consistent with the prevalence-shift result of Section 4.3, under which that correction likewise makes E0 worse. Both directions point to the same thing, namely that the single-task arms have no systematic deviation that needs post-hoc correction.

To rule out an artefact of the binning scheme, Table 13 gives a comparison of equal-width and equal-mass binning.

**Table 13** Sensitivity to the binning scheme. Equal-mass binning guarantees the same number of samples in each bin, and equal-width binning divides 0 to 1 uniformly.

| Arm | Equal-width ECE | Equal-mass ECE | Difference |
|---|---|---|---|
| E0 | 0.031 | 0.037 | +0.006 |
| E1 | 0.024 | 0.020 | −0.004 |
| E2 | 0.136 | 0.136 | 0.000 |
| E3 | 0.149 | 0.149 | 0.000 |
| E4 | 0.123 | 0.123 | 0.000 |
| E5 | 0.122 | 0.122 | 0.000 |

The two binning schemes give nearly identical values on the multi-task arms, differing by no more than 0.001. The differences are slightly larger on the single-task arms, with E0 higher by 0.006 under equal-mass binning and E1 lower by 0.004. This shows that the high error of the multi-task arms is not created by bin boundaries, because it exists under both schemes. The reliability diagram of Figure 9 gives the same conclusion in graphical form.

![Figure 9](fig3_calibration.png)

**Figure 9** Reliability diagrams of E5 on the three endpoints any disease, DR and media opacity. The dashed line is perfect calibration. The deviation in the low-probability segment is not a slope problem and cannot be corrected by temperature scaling.

Figure 10 places the per-endpoint errors of E3 and E5 side by side after sorting by prevalence. The error is not monotone in prevalence. Drusen has a prevalence of 0.072 and an error of 0.217, higher than abnormal cup-to-disc ratio at a prevalence of 0.142.

![Figure 10](fig12_ece_by_endpoint.png)

**Figure 10** Per-endpoint expected calibration error of E3 and E5. The eight endpoints are ordered by decreasing prevalence from left to right.

We next trace the source of the calibration error. The sharpness and binning explanations have been ruled out above, and the remaining possible source is the position of the score distribution. Table 14 tests this directly. For each endpoint of each experimental arm, the mean logit on the test set and the endpoint logit prevalence \(\log(\pi/(1-\pi))\) were computed, and then their correlation coefficient and slope were examined.

**Table 14** Relationship between the logit centre and the logit prevalence. The gap is the mean logit minus the logit prevalence. The correlation coefficient and slope are computed over the eight endpoints.

| Arm | Endpoints | Correlation r | Slope | Mean absolute gap | Maximum absolute gap | Mean ECE |
|---|---|---|---|---|---|---|
| E2 | 8 | 0.864 | 0.872 | 0.587 | 1.499 | 0.136 |
| E3 | 8 | 0.819 | 0.819 | 0.725 | 1.766 | 0.149 |
| E4 | 8 | 0.850 | 1.019 | 0.729 | 1.310 | 0.123 |
| E5 | 8 | 0.813 | 1.024 | 0.734 | 2.096 | 0.122 |

The correlation coefficients of the four multi-task arms are between 0.813 and 0.864 and the slopes between 0.819 and 1.024. In other words, the logit centres of the shared head line up almost one-to-one with the endpoint prevalence, following the prevalence as a whole, but with a mean absolute gap of 0.59 to 0.73 on each endpoint. This analysis does not apply to the single-task arms, which have only one endpoint and cannot support a cross-endpoint regression.

A slope close to 1 is a key piece of information. If the slope were markedly below 1, the scores would be compressed and temperature scaling should work. The measured slopes are between 0.82 and 1.02, a compression ratio close to 1, indicating that the scores of the endpoints are not flattened as a whole and the problem is that the centre of each endpoint sits at the wrong position. A position shift cannot be corrected by changing sharpness, which is consistent with the results of Table 12.

Table 15 gives the endpoint-by-endpoint values taking E5 as the example.

**Table 15** Per-endpoint logit shift of E5. The logit prevalence and the mean logit are both computed on the test set, and the fitted shift is the single-parameter translation obtained by minimising binary cross-entropy on the validation set.

| Endpoint | Prevalence | Logit prevalence | Mean logit | Gap | Fitted shift | ECE raw | ECE prevalence shift | ECE Platt |
|---|---|---|---|---|---|---|---|---|
| any disease | 0.791 | +1.33 | +0.54 | −0.79 | +1.48 | 0.196 | 0.073 | 0.038 |
| DR | 0.194 | −1.43 | −1.18 | +0.24 | −1.63 | 0.124 | 0.031 | 0.022 |
| media opacity | 0.163 | −1.64 | −1.59 | +0.05 | −1.17 | 0.119 | 0.024 | 0.043 |
| abnormal cup-to-disc ratio | 0.142 | −1.80 | −1.54 | +0.26 | −1.33 | 0.113 | 0.069 | 0.027 |
| tessellated fundus | 0.083 | −2.40 | −2.50 | −0.10 | −1.81 | 0.110 | 0.039 | 0.025 |
| drusen | 0.072 | −2.56 | −1.27 | +1.29 | −2.33 | 0.217 | 0.028 | 0.009 |
| AMD | 0.048 | −2.98 | −4.02 | −1.05 | −1.97 | 0.064 | 0.025 | 0.016 |
| myopic change | 0.050 | −2.94 | −5.04 | −2.10 | −2.30 | 0.033 | 0.021 | 0.017 |

The direction and magnitude of the gap differ greatly across endpoints. The mean logit of drusen is 1.29 above the prevalence, a clear overconfidence. Myopic change is 2.10 below, a clear over-conservatism. These two opposite deviations appear simultaneously on the same set of shared features, so a single global scalar temperature naturally cannot correct both at once. The correlation coefficient between the single-parameter shifts fitted on the validation set and the logit prevalence is 0.967, indicating that the fitted translation amounts themselves track the prevalence, which provides the basis for the zero-parameter correction of the next section.

On this basis the tiers of post-hoc correction were compared. If the error comes mainly from position, then a shift that uses only the validation-set prevalence should remove most of it. Table 16 places the seven tiers side by side, including the raw scores and six corrections, all only read or fitted on the validation set.

**Table 16** Post-hoc correction ladder. All corrections are fitted or read only on the validation set, and the test set is used only for scoring. Values are the arithmetic mean of the eight endpoint ECE values. The shared Platt column fits one pair of slope and intercept across all endpoints.

| Arm | Raw | Temperature | Prevalence shift | Fitted shift | Platt | Isotonic regression | Shared Platt |
|---|---|---|---|---|---|---|---|
| E0 | 0.031 | 0.025 | 0.068 | 0.037 | 0.033 | 0.038 | 0.033 |
| E1 | 0.024 | 0.031 | 0.077 | 0.028 | 0.032 | 0.025 | 0.032 |
| E2 | 0.136 | 0.141 | 0.038 | 0.038 | 0.028 | 0.027 | 0.084 |
| E3 | 0.149 | 0.152 | 0.036 | 0.035 | 0.029 | 0.026 | 0.092 |
| E4 | 0.123 | 0.133 | 0.050 | 0.038 | 0.030 | 0.031 | 0.091 |
| E5 | 0.122 | 0.124 | 0.039 | 0.031 | 0.025 | 0.029 | 0.083 |

The results fall into two groups. On the multi-task arms, prevalence shift reduced the error from 0.136, 0.149, 0.123 and 0.122 to 0.038, 0.036, 0.050 and 0.039 respectively, a reduction of 0.072 to 0.113. This correction has only one number read from the validation-set prevalence and no tunable parameter. Platt scaling, which adds one slope parameter, reduces further to 0.028 to 0.030, a marginal gain of only about 0.008.

On the single-task arms the same correction is instead harmful. E0 rose from 0.031 to 0.068 and E1 from 0.024 to 0.077. The reason lies in the gap structure of Table 15. A single-task arm has only one endpoint, and its output is already aligned to the prevalence of that endpoint, so applying a prevalence shift again pushes the centre too far. This contrast shows that the applicable scope of the correction is determined by the data and cannot be applied indiscriminately.

A further contrast shows that the position shift must be handled endpoint by endpoint. Pooling all samples of the eight endpoints and fitting one shared pair of Platt parameters, one slope plus one intercept, reduced the mean error of the multi-task arms from 0.122 to 0.149 down to 0.083 to 0.092, a reduction of about thirty per cent. Per-endpoint translation uses only the eight prevalence values and brings the error down to 0.036 to 0.050. The two parameters of the shared mapping do move, and in the right direction, but it has only one intercept and cannot align eight different positions at once. The shared slope was fitted to 0.734 to 0.915 on the multi-task arms, below 1, indicating that the shared mapping also flattens the scores somewhat. Position and scale are bound in the same pair of parameters, and both ends can only reach a compromise.

The left side of Figure 11 places the tiers of correction side by side, and the right side scatters the fitted shift against the logit prevalence. The points of the four multi-task arms lie almost on the diagonal, indicating that the fitted translation amounts are the prevalence itself.

![Figure 11](fig16_recalibration_ladder.png)

**Figure 11** Post-hoc correction ladder and shift diagnostics. The left panel shows the test-set mean per-disease ECE under five tiers, namely the raw scores, temperature, Platt, isotonic regression and shared Platt in order, and the right panel shows the translation amount fitted on the validation set for each endpoint against the logit prevalence.

The performance of temperature scaling and isotonic regression deserves a separate comparison. Temperature was ineffective on all six arms, and isotonic regression was close to Platt on the multi-task arms and level with or slightly worse than the raw scores on the single-task arms. Isotonic regression as a non-parametric method has been systematically evaluated in earlier comparative studies [25]. Its cost is a slight loss of discrimination, with the macro AUROC of E5 falling from 0.916 to 0.908 and that of E4 from 0.898 to 0.879. Platt and prevalence shift are both monotone transformations and leave the AUROC completely unchanged. This difference matters little where only probabilities are needed, and needs to be stated where discrimination and probabilities are reported together.

Figure 12 plots the macro AUROC and the mean calibration error before and after temperature scaling together, and it can be seen that discrimination does not move at all while the error rises slightly after scaling.

![Figure 12](fig13_headline_calibrated.png)

**Figure 12** Macro AUROC and mean per-disease ECE before and after temperature scaling. The left panel shows that discrimination is completely unchanged, and the right panel shows that the calibration error rises slightly after scaling.

The calibration conclusions also need cross-seed verification. The calibration conclusions of the previous two paragraphs rest on a single training run. Whether the diagnosis of the position shift and the effect of the prevalence shift are merely the coincidence of one training run requires repeated testing. This section redoes the entire correction ladder on the four seeds, with all parameters taken from the validation-set predictions of the corresponding seed and the test set used only for scoring. Table 17 gives the five-tier results averaged over the four seeds.

**Table 17** Mean per-disease calibration error across four training runs. All correction parameters are fitted or read on the validation set, and the test set is used only for scoring. Values are the arithmetic mean over the four seeds.

| Arm | Raw | Temperature | Per-endpoint temperature | Prevalence shift | Fitted shift |
|---|---|---|---|---|---|
| E0 | 0.037 | 0.043 | 0.043 | 0.053 | 0.033 |
| E1 | 0.037 | 0.048 | 0.048 | 0.061 | 0.036 |
| E2 | 0.132 | 0.139 | 0.138 | 0.039 | 0.036 |
| E3 | 0.143 | 0.151 | 0.150 | 0.037 | 0.034 |
| E4 | 0.129 | 0.138 | 0.136 | 0.042 | 0.035 |
| E5 | 0.117 | 0.121 | 0.121 | 0.039 | 0.035 |

Temperature scaling increased the error in every seed on all four multi-task arms. E2 rose from 0.132 to 0.139, E3 from 0.143 to 0.151, E4 from 0.129 to 0.138 and E5 from 0.117 to 0.121. The results of per-endpoint temperature were almost identical to a single temperature, at 0.150 for E3 and 0.121 for E5. Four seeds and four arms make sixteen comparisons in total, and the direction had no exception.

Prevalence shift decreased the error in every seed on all four multi-task arms, bringing it down to 0.037 to 0.042. The reduction was 0.078 to 0.106. The fitted shift was slightly lower still, falling at 0.034 to 0.036, and the two differ by less than 0.005. A number read directly from the prevalence and a number fitted by minimising cross-entropy have almost the same effect.

The direction on the single-task arms is opposite. The error of E0 rose from 0.037 to 0.053 and that of E1 from 0.037 to 0.061. Temperature likewise increased the error on E1, from 0.037 to 0.048, and on E0 from 0.037 to 0.043. These two are consistent with the multi-task arms, indicating that temperature only increases the error when there is no position deviation.

Figure 13 plots each seed as a polyline. The polylines of the four multi-task arms all turn up at the temperature step and all turn down at the prevalence step. The shapes are highly similar across the four seeds.

![Figure 13](fig20_calibration_replication.png)

**Figure 13** Repeatability of calibration correction. The left panel shows the test-set mean per-disease error of the four multi-task arms under five correction tiers, with thin lines for individual seeds and thick lines for the four-run mean. The right panel shows the between-group comparison of four correction tiers.

The diagnosis of the position shift itself can also be tested across seeds. Table 18 gives the ranges of the correlation coefficient and slope for each arm over the four seeds.

**Table 18** Cross-seed ranges of the relationship between the logit centre and prevalence. The correlation coefficient and slope are computed separately for each seed, taking values over the eight endpoints.

| Arm | Correlation lower bound | Correlation upper bound | Slope lower bound | Slope upper bound |
|---|---|---|---|---|
| E2 | 0.821 | 0.864 | 0.816 | 0.964 |
| E3 | 0.805 | 0.891 | 0.819 | 1.003 |
| E4 | 0.818 | 0.850 | 0.819 | 1.019 |
| E5 | 0.806 | 0.902 | 1.024 | 1.081 |

The four arms give sixteen groups of estimates in total, with correlation coefficients all above 0.805 and slopes all between 0.816 and 1.081. No seed showed marked compression, that is, a slope far below 1. The diagnosis of location-type miscalibration is therefore not a feature of a single training run, and it holds stably across the four seeds.

The slope of E5 is the only one among the four arms that is consistently greater than 1, ranging from 1.024 to 1.081. This detail agrees with the gap structure of Table 15. The centre of E5 moves with prevalence by an amplitude slightly larger than the prevalence itself, a slight over-expansion that is exactly the opposite of compression.

### 4.4 Operating points, threshold transfer and clinical utility

This section examines the threshold source, the transfer drop and clinical utility together. Table 19 gives the Youden operating points, with thresholds determined on the 576 validation images, frozen and then applied to the test set.

**Table 19** Youden operating points. Thresholds are determined on the validation set, and the test set is used only for evaluation.

| Arm | Threshold | Validation sensitivity | Validation specificity | Test sensitivity | Test specificity |
|---|---|---|---|---|---|
| E0 | 0.239 | 0.908 | 0.821 | 0.855 | 0.868 |
| E1 | 0.402 | 0.782 | 0.919 | 0.766 | 0.920 |
| E2 | 0.591 | 0.885 | 0.857 | 0.790 | 0.878 |
| E3 | 0.542 | 0.885 | 0.837 | 0.863 | 0.851 |
| E4 | 0.760 | 0.877 | 0.857 | 0.798 | 0.891 |
| E5 | 0.487 | 0.902 | 0.844 | 0.879 | 0.884 |

The results at the Youden operating point are relatively smooth. The validation sensitivity of the six arms is between 0.782 and 0.908, and after freezing to the test set between 0.766 and 0.879. E5 has a test sensitivity of 0.879 and specificity of 0.884 at this operating point, the most balanced among the six arms. The test sensitivity of E3, 0.863, is close to that of E5, with specificity 0.033 lower.

The situation at the high-specificity operating point is much more complicated. Table 20 gives the results at 95% specificity, and the last column is the test-matched operating point (upper bound) computed for comparison, which the training and validation pipeline does not use.

**Table 20** High-specificity operating point. The threshold is the cut-off value corresponding to the highest sensitivity satisfying the 95% specificity lower bound. The test-matched operating point (upper bound) sensitivity matches this specificity directly using the test labels and serves only as a comparison.

| Arm | Validation threshold | Validation sensitivity | Test sensitivity | Test specificity | Test-matched operating point (upper bound) | Threshold-transfer drop |
|---|---|---|---|---|---|---|
| E0 | 0.564 | 0.723 | 0.661 | 0.957 | 0.677 | 0.016 |
| E1 | 0.517 | 0.706 | 0.645 | 0.950 | 0.637 | −0.008 |
| E2 | 0.787 | 0.697 | 0.653 | 0.950 | 0.653 | 0.000 |
| E3 | 0.830 | 0.672 | 0.581 | 0.955 | 0.597 | 0.016 |
| E4 | 0.890 | 0.689 | 0.629 | 0.952 | 0.629 | 0.000 |
| E5 | 0.836 | 0.705 | 0.540 | 0.971 | 0.766 | 0.226 |

If one selects on the test set only the highest sensitivity satisfying 95% specificity, E5 obtains 0.766, 0.089 higher than the 0.677 of E0. This number appears to support E5 as the best at this operating point. This ranking does not hold, because the act of selecting the threshold used the test labels.

After freezing the threshold on the validation set, the test sensitivity of E5 falls to 0.540 and the actual specificity rises to 0.971. E0 falls from 0.723 to 0.661 with an actual specificity of 0.957. In the single training run E5 is 0.121 lower than E0, with a paired bootstrap interval of −0.192 to −0.050 lying entirely below zero. Table 20 has only the seed-42 training run, and this conclusion needs repeated verification to hold. Table 21 redoes this step on the four seeds, and Figure 14 plots the results together.

**Table 21** Four replicates at the high-specificity operating point. Each cell gives the mean and across-seed standard deviation over the four seeds. The test-matched operating point sensitivity matches 95% specificity directly on the test set and serves only as an upper bound on discrimination. The low-FPR pAUC is the standardised partial area over the interval with false-positive rate not exceeding 0.10.

| Arm | Frozen-threshold sensitivity | Test-matched operating point | Threshold-transfer drop | Excess specificity | Local ROC slope | Low-FPR pAUC |
|---|---|---|---|---|---|---|
| E0 | 0.637 ± 0.034 | 0.702 ± 0.082 | 0.065 ± 0.114 | 0.0117 ± 0.0195 | −4.12 ± 1.28 | 0.790 ± 0.036 |
| E1 | 0.611 ± 0.025 | 0.671 ± 0.115 | 0.060 ± 0.120 | 0.0122 ± 0.0193 | −4.22 ± 1.88 | 0.765 ± 0.037 |
| E2 | 0.635 ± 0.018 | 0.647 ± 0.030 | 0.012 ± 0.038 | 0.0040 ± 0.0078 | −5.31 ± 0.61 | 0.762 ± 0.019 |
| E3 | 0.611 ± 0.050 | 0.645 ± 0.043 | 0.034 ± 0.064 | 0.0112 ± 0.0150 | −4.58 ± 0.93 | 0.776 ± 0.009 |
| E4 | 0.631 ± 0.023 | 0.645 ± 0.033 | 0.014 ± 0.054 | 0.0040 ± 0.0073 | −5.57 ± 0.78 | 0.765 ± 0.020 |
| E5 | 0.621 ± 0.055 | 0.760 ± 0.018 | 0.139 ± 0.060 | 0.0204 ± 0.0024 | −5.65 ± 0.85 | 0.801 ± 0.027 |

Table 21 corrects the single-run reading. The frozen sensitivity mean of E5, 0.621, differs from the 0.637 of E0 by 0.016, and the seed-by-seed paired difference is positive in only two of the four runs. The paired differences against E2, E3 and E4 are −0.014, +0.010 and −0.010 respectively, likewise all positive twice. In other words, by the ranking of frozen-threshold sensitivity the six arms did not separate across seeds. The drop of −0.121 in the seed-42 run lands at the end of E5's own distribution, whose four results are 0.540, 0.637, 0.645 and 0.661.

The ranking given by the test-matched operating point is very stable. E5 is 0.760 ± 0.018, the other five arms lie between 0.645 and 0.702, and the three multi-task baselines all have means between 0.645 and 0.647. The paired differences of E5 relative to E2, E3 and E4 are +0.113, +0.115 and +0.115, positive in all four runs, with standard deviations of only 0.013 to 0.047. The low-FPR pAUC gives a consistent conclusion. E5 is 0.801, the highest among the six arms, with a difference of +0.039 relative to E2 that is positive in all four runs. What high-specificity screening truly cares about is precisely this segment of the ROC, to whose shape the area under the whole curve is not sensitive.

The drop itself also has a stable structure. After the drop column of Table 20 is recomputed on the four seeds, E5 is 0.139 ± 0.060, positive in all four runs. E0 is 0.065 ± 0.114, positive only three times. E2 and E4 are 0.012 and 0.014, each positive twice. Combining the 24 training runs, the drop is positive 16 times with a mean of 0.054. A positive drop is the norm, and the arms differ in magnitude.

The source of the magnitude can be decomposed into two measurable quantities. The first is the amount by which the specificity actually achieved by the frozen threshold on the test set exceeds 0.95, denoted excess specificity. E5 is +0.0204 ± 0.0024, E0 is +0.0117, and E2 and E4 are only +0.0040. The second is the local slope of the ROC at that point. E5 is −5.65, E2 is −5.31 and E4 is −5.57, and the curves of all three multi-task arms are steep. Multiplying the two terms gives the sensitivity loss that the excess specificity should exchange for. E5 is 0.115, the measured drop is 0.139, so the product explains 83%. The excess specificity of E2 and E4 is close to zero, so the product is also close to zero, consistent with their drops of 0.012 and 0.014.

The source of the excess specificity is an overall translation of the negative scores. The test-set negative mean score of E5 is 0.0201 ± 0.0014 lower than the validation set, the largest and most stable shift among the six arms. The other five arms lie between −0.0125 and −0.0170 with across-seed standard deviations of 0.0042 to 0.0155. If the negative distribution of each arm is translated as a whole by the same amount and then truncated with the validation threshold, the expected specificity differs from the measured value by about 0.011 on average, with a single-run maximum of 0.026. This check shows that the shift is an overall translation and that the distribution shape does not change noticeably. The left column of Figure 14 places the two conventions side by side, and Figure 15 gives the density comparison of the negative scores.

![Figure 14](fig14_threshold_transfer.png)

**Figure 14** DR sensitivity at the 95% specificity operating point. The left panel shows the four-run mean of each arm, with error bars as the across-seed standard deviation and dots as single training runs, light colours for the test-set result after freezing the validation threshold and dark colours for the upper bound matched on the test set after the fact. The right panel shows the correspondence between excess specificity and the threshold-transfer drop, with one point per training run, the dashed line as the least-squares fit and r as their Pearson correlation coefficient.

![Figure 15](fig15_score_shift.png)

**Figure 15** Predicted score density of DR negative samples. The solid line is the validation set and the dashed line the test set, from the seed-42 training run. The title gives the mean and standard deviation over the four seeds of the shift of the test-set negative mean score relative to the validation set.

Putting the two things together, the drop of E5 is no longer evidence of the worst stability. Its negative distribution is about 0.003 to 0.008 lower than the other arms, and this shift barely changes across the four seeds. Superimposed on it is a steeper ROC, so the same shift exchanges for a larger sensitivity loss. The ranking of the drop reflects the product of curve steepness and shift magnitude, whereas the ranking of discrimination is given by the test-matched operating point. E5 is towards the back in the former ranking and towards the front in the latter, and both results come from the same set of numbers.

Combining the 24 training runs, the correlation coefficient between excess specificity and the drop is 0.93, and the correlation coefficient between the drop predicted from the slope and the measured value is 0.93. The samples of a single arm are insufficient to support this fit, but the six arms with 24 runs combined can. This relationship also explains why the drops of E2 and E4 are close to zero. Their negative distributions nearly coincide between the two sets, the excess specificity is only 0.004, and the steep ROC is not triggered.

Clinical utility converts the same set of thresholds into more intuitive quantities. Table 22 converts the same set of frozen thresholds into quantities more intuitive in a screening workflow. TP, FP, TN and FN are the actual counts on the 640 test images, PPV and NPV are their ratios, and the last two columns are converted per 100 examinees.

**Table 22** Clinical utility at the fixed operating point. Thresholds come from Table 20, the test set has 640 images with prevalence 0.194, and all counts are from the single seed-42 training run.

| Arm | TP | FP | TN | FN | PPV | NPV | Missed per 100 | False alarms per 100 |
|---|---|---|---|---|---|---|---|---|
| E0 | 82 | 22 | 494 | 42 | 0.788 | 0.922 | 6.56 | 3.44 |
| E1 | 80 | 26 | 490 | 44 | 0.755 | 0.918 | 6.88 | 4.06 |
| E2 | 81 | 26 | 490 | 43 | 0.757 | 0.919 | 6.72 | 4.06 |
| E3 | 72 | 23 | 493 | 52 | 0.758 | 0.905 | 8.12 | 3.59 |
| E4 | 78 | 25 | 491 | 46 | 0.757 | 0.914 | 7.19 | 3.91 |
| E5 | 67 | 15 | 501 | 57 | 0.817 | 0.898 | 8.91 | 2.34 |

In the single training run, E5 has the highest PPV at 0.817 and the fewest false alarms at 2.34 per 100 people. The cost is the most missed cases at 8.91 per 100 people, 2.35 more than the 6.56 of E0. If one ranks by the relative cost of missed cases and referrals, this training run's landing point is unfavourable to E5. A single seed cannot distinguish whether this is an arm difference or a threshold landing point, and the four replicates below give the answer.

This step likewise needs repetition. Table 23 places the four utility metrics on the four seeds side by side, with the threshold still determined run by run at 95% specificity on the validation set.

**Table 23** Four replicates of clinical utility at the fixed operating point. Each cell gives the mean and across-seed standard deviation over the four seeds, with the threshold determined seed by seed on the validation set.

| Arm | PPV | NPV | Missed per 100 | False alarms per 100 |
|---|---|---|---|---|
| E0 | 0.808 ± 0.071 | 0.917 ± 0.006 | 7.03 ± 0.66 | 3.09 ± 1.57 |
| E1 | 0.802 ± 0.082 | 0.911 ± 0.005 | 7.54 ± 0.48 | 3.05 ± 1.56 |
| E2 | 0.769 ± 0.028 | 0.916 ± 0.003 | 7.07 ± 0.35 | 3.71 ± 0.63 |
| E3 | 0.796 ± 0.056 | 0.911 ± 0.010 | 7.54 ± 0.97 | 3.12 ± 1.21 |
| E4 | 0.768 ± 0.023 | 0.915 ± 0.004 | 7.15 ± 0.45 | 3.71 ± 0.59 |
| E5 | 0.834 ± 0.014 | 0.914 ± 0.011 | 7.34 ± 1.06 | 2.38 ± 0.20 |

The picture after replication differs from the single run. The PPV mean of E5, 0.834, is 0.027 higher than the 0.808 of E0, but the paired difference is positive in only two of the four runs, with a standard deviation of 0.061, larger than the difference itself. The differences relative to E2 and E4 are +0.065 and +0.066, positive in all four runs, with standard deviations of 0.034 and 0.028. The difference in false-alarm counts is clearer. E5 is 2.38 ± 0.20, E0 is 3.09 ± 1.57, and E2 and E4 are 3.71. Relative to E2 and E4, E5 had fewer false alarms in all four training runs.

The conclusion on missed cases has to be much more conservative. E5 is 7.34 ± 1.06 and E0 is 7.03 ± 0.66, a difference of +0.31 that is positive in two of the four runs. The differences relative to E1 and E3 are instead negative. The 8.91 missed cases in the single training run are the highest among the four seeds, and seed 45 has only 6.56, of the same order as E0. Therefore the claim that E5 misses more does not hold under replication, and its missed-case count at this operating point is at the same level as the other five arms.

Only one finding holds stably. E5 has fewer false alarms and a higher PPV relative to the two multi-task baselines, in a consistent direction across the four training runs. Its missed cases are not systematically worse, contrary to the single-run reading. This difference comes directly from the threshold. The negative distribution of E5 shifts down stably by 0.020, so the frozen threshold lands further to the right, giving an actual specificity of 0.970, two percentage points above the target. The rise in specificity suppresses false alarms and at the same time raises missed cases. In the single training run, seed 42 happened to land on the side with the largest shift, and both effects were amplified.

Decision curves give another view of the same set of thresholds from the perspective of net benefit. Figure 16 gives the net benefit curves of E5 on four endpoints. The threshold runs from 0.05 to 0.50, and the model curve is placed alongside two reference lines.

![Figure 16](fig7_decision_curves.png)

**Figure 16** Decision curves of E5 on DR, any disease, media opacity and drusen. The net benefit of treating none is identically zero. (The curves come from the single seed-42 training run. Net-benefit intervals under the four replicates were not computed, so the reading of this section is limited to qualitative comparison.)

The four endpoints have different shapes. The curves of DR and media opacity are markedly above the treat-all line in the interval 0.10 to 0.30. At threshold 0.20, the net benefits of the two endpoints are 0.118 and 0.102 respectively, and the treat-all lines are −0.008 and −0.047. Any disease has a prevalence of 0.791, so the net benefit of the treat-all line is itself high. At threshold 0.20 the model is 0.737 and treat-all is 0.738, nearly coinciding, and only after 0.40 does the model pull ahead by 0.012. Drusen has a prevalence of 0.072, and at threshold 0.10 the model's net benefit is −0.005, higher than the −0.031 of treat-all but still negative in absolute value, so the model has no usable decision interval on this endpoint.

The rankings of net benefit and AUROC are not always consistent. Drusen has an AUROC of 0.800, on the low side among the eight endpoints, and is also weak on the decision curve. This phenomenon is more pronounced on endpoints with large calibration error. Net benefit uses the absolute level of the probabilities, so an endpoint that ranks well but has an off-centre loses out on the curve. The curves of Figure 16 come from the single seed-42 training run, and this paper did not compute net-benefit intervals under the four replicates, so the reading of this section is limited to qualitative comparison.

### 4.5 Quality stratification and inference-time intervention

This section examines performance under quality stratification and directly tests the causal role of the router with inference-time interventions. Table 24 and Figure 17 give the macro AUROC stratified by soft quality. The good-quality tier has only 9 images and cannot be estimated, so it is omitted from the table.

**Table 24** Macro AUROC stratified by soft quality. Stratification is by the maximum of the fused quality vector. The usable tier has 546 images and the poor tier 85.

| Arm | Usable-tier AUROC | Poor-tier AUROC | Two-tier difference |
|---|---|---|---|
| E0 | 0.929 | 0.947 | +0.018 |
| E1 | 0.931 | 0.930 | −0.001 |
| E2 | 0.890 | 0.935 | +0.044 |
| E3 | 0.901 | 0.951 | +0.050 |
| E4 | 0.891 | 0.941 | +0.050 |
| E5 | 0.910 | 0.953 | +0.043 |

At first glance the poor-tier AUROC is higher than the usable-tier, as if the model were more accurate on inferior images. This reading does not hold. The case composition of the two tiers differs, with DR prevalence 0.082 in the poor tier and 0.212 in the usable tier, a 2.6-fold difference. The poor tier has fewer positive samples, and AUROC is more sensitive to a few high-scoring positives when positives are scarce, so its value tends to be inflated.

This finding has a direct impact on the interpretation of quality routing. The multi-task arms all have poor-tier AUROC above 0.935, which looks as if quality routing played a role. But the prevalence difference between the two tiers shows that the more likely explanation is that the poor-tier samples are themselves easier to separate. The inference-time intervention of Section 4.5 gives another piece of evidence for the same conclusion.

![Figure 17](fig11_quality_strata.png)

**Figure 17** Macro AUROC of the usable and poor tiers. The numbers on the bars are point estimates and the horizontal axis is annotated with sample size. The good-quality tier has only 9 images and is not included.

The actual values taken by the router and inference-time intervention are direct means of testing its causal role. Table 25 gives the three weights of the router after training and the change after forcibly rewriting the weights back to their fixed values at inference time.

**Table 25** Actual values taken by the router and inference-time intervention. Weights are normalised to 1 for good quality. Maximum deviation is the largest absolute difference of the three weights relative to the fixed baseline. AUROC change after clamping is the test-set macro difference after rewriting the weights back to 1, 0.5, 0.

| Arm | Good-quality weight | Usable-quality weight | Poor-quality weight | Maximum deviation | AUROC change after clamping | Maximum probability change |
|---|---|---|---|---|---|---|
| E0 | 1.000 | 0.500 | 0.000 | 0.000 | — | — |
| E1 | 1.000 | 0.501 | 0.000 | 0.001 | 3.1×10⁻⁵ | 0.001 |
| E3 | 1.000 | 0.504 | 0.000 | 0.004 | 1.9×10⁻⁵ | 0.007 |
| E4 | 1.000 | 0.506 | −0.002 | 0.010 | 1.9×10⁻⁵ | 0.036 |
| E5 | 1.000 | 0.506 | 0.000 | 0.006 | 4.1×10⁻⁶ | 0.008 |

All three monotone-routing arms stayed near their initialisation. The poor-quality weight remained at the \(10^{-4}\) level, the usable-quality weight at 0.501 to 0.506, and the good-quality weight fixed at 1. The maximum deviation was 0.001 to 0.006. Free linear routing deviated further, to 0.010, and its poor-quality weight fell to a negative value of −0.002.

The results of the inference-time intervention are more direct. After rewriting the router parameters back to their fixed values, the macro AUROC of E5 changed by only 4.1×10⁻⁶, with a maximum single-image probability change of 0.008. E4 had the largest probability change at 0.036, and its AUROC change was still only 1.9×10⁻⁵.

This set of numbers changes our interpretation of the source of the E3 gain. Since rewriting the weights at inference time barely changes the output, the difference of E3 relative to E2 is unlikely to come from a reallocation of quality weights. A more reasonable explanation is a change in the training trajectory. Monotone routing applied a small, direction-restricted perturbation to the fusion scalar during training, with a mean perturbation of 0.003 for E3, 0.008 for E4 and 0.004 for E5. This perturbation changed the gradient path of the shared head under that perturbation and eventually landed at a different local solution.

The replication results of Section 4.2 add a qualification to this explanation. Since the landing point itself varies with the seed, the local-solution difference brought by the perturbation also includes seed chance. The difference of E3 relative to E2 is only +0.002 across the four replicates, consistent with this reading. The perturbation did change the training trajectory, but the direction of the change is not fixed.

The results of E4 support the other side of the same explanation. Free linear routing allows larger perturbations, with a mean of 0.008 and a maximum single-image perturbation of 0.010, and its difference after four replicates is −0.002. A larger perturbation did not bring a stable improvement, which shows that the role of the monotone constraint lies in limiting the perturbation amplitude and preserving its direction, and that it did not let the model learn a new set of quality weights. Figure 18 plots the two pieces of evidence together.

![Figure 18](fig18_router_intervention.png)

**Figure 18** Router deviation and clamping effect. The left panel shows the absolute difference between the learned and fixed weights at each quality tier on a logarithmic vertical axis. The right panel shows the maximum single-image probability change and the macro AUROC change after forcibly rewriting the weights back to their fixed values.

The gain mechanism of E5 differs from that of E3. The backbone router contains a two-layer perceptron and has more parameters, so the difference of E5 relative to E3 may come from the quality conditioning or may merely come from the extra trainable layer. Table 26 separates these two possibilities with three inference-time substitutions.

**Table 26** Inference-time substitutions of the E5 backbone router. Uniform mixture replaces the softmax output with three thirds, preserving the architecture and all weights. Zeroed router sets the weights and biases of the last layer to zero, equivalent to the training initial state. Quality permutation randomly shuffles the quality vectors among images, with 10 resamples. The column relative to trained is the difference from the trained macro AUROC.

| Substitution | Macro AUROC | Relative to trained | Maximum single-image probability change |
|---|---|---|---|
| trained | 0.916 | — | — |
| uniform mixture | 0.916 | +0.0001 | 0.175 |
| zeroed router | 0.916 | +0.0001 | 0.175 |
| quality permutation | 0.912 | −0.004 | — |

The weights on the three backbones barely vary with the image. The Swin slot averages 0.385 with standard deviation 0.0043 and coefficient of variation 1.1%. The RETFound slot averages 0.271 with standard deviation 0.0044. The Vim slot averages 0.344 with standard deviation 0.0020. The widest value range of the three weights across all test images is only 0.019. What the router learned is close to a constant mixing proportion and it barely read the quality vector.

Replacing the softmax output with uniform thirds changed the macro AUROC by only 0.0001. Zeroing the router parameters gives the same value, because zero initialisation corresponds exactly to a uniform mixture. Both substitutions preserve the architecture and all remaining weights, so this control shows that the gain of E5 relative to E3 is unrelated to the quality conditioning and its source is that layer of parameters itself.

The quality-permutation result needs a careful reading. It lowered the macro AUROC to 0.912, 0.004 below trained and also below uniform mixture. The reason is that the quality vector is used twice in E5, once into the backbone router and once into the bilinear fusion inside each backbone block. Shuffling the quality vector perturbs both pathways at once, so it cannot be attributed to the backbone router alone. The uniform mixture is the clean control.

The quality pathway itself has one further test. Replacing the quality vector of every image with fixed thirds barely changed the macro AUROC of the four arms. E2 went from 0.896 to 0.895, E3 from 0.906 to 0.905, E4 from 0.898 to 0.897 and E5 from 0.916 to 0.916. The changes of the four arms were all within 0.001, while the maximum single-image probability change reached 0.41 to 0.64. The quality vector changed the absolute level of the probabilities and barely changed the ranking.

This set of numbers draws the mechanism interpretation of the whole paper to a single point. Quality information participated in parameter updates during training, and its contribution to ranking at inference is small. The macro differences of E3 and E5 both arose from the training trajectory. When judging modules of this kind, inference-time substitution is more informative than inspecting the learned weights.

---

## 5 Discussion

### 5.1 Principal findings

This paper compared six experimental arms on RFMiD real pixels, training each arm four times. Six conclusions are relatively solid.

First, component gains from a single training run do not survive a change of seed. The macro difference of E3 relative to E2 is +0.010 in the main result, and after four replicates the mean is +0.002, positive only twice. The difference of E4 relative to E3 is −0.008 in the main result, and after four replicates −0.002, likewise positive only twice. These two groups were originally taken as evidence that the monotone constraint is necessary, and after replication they count only as the landing point of one training run. The across-seed standard deviation of Section 4.2 is 0.005 to 0.006, of the same order as the half-width of a single paired interval, so a single interval markedly underestimates the total uncertainty.

Second, quality-conditioned backbone routing is the only reproducible increment. The macro difference of E5 relative to E3 is positive in all four replicates, with mean +0.014. On the DR endpoint shared by all six arms, the difference is +0.013, likewise positive in all four. The macro and single-endpoint conventions corroborate each other, indicating that this gain is not supported by some low-prevalence endpoint.

Third, backbone routing at the same time compressed the training-to-training dispersion. The four-run span of E5's macro average is 0.004 with standard deviation 0.0018, and the other five arms span 0.0051 to 0.0085. On the DR endpoint, the standard deviation of E5, 0.0032, is the smallest among the six arms. This effect is completely invisible in the result of a single training run and only appears after replication. It has more practical significance than the +0.014 mean, because a design with smaller variance is expected to behave more stably on new data.

Fourth, the shared head brings a clear calibration cost, and temperature scaling cannot relieve it. The mean per-disease error of the multi-task arms across the four replicates is 0.117 to 0.143, and that of the single-task arms is 0.037. Temperature scaling increased the error in every seed of all four multi-task arms. This cost can be traced to the position difference between the logit centre and the endpoint prevalence. The correlation coefficients of the four multi-task arms are 0.805 to 0.902 and the slopes 0.816 to 1.081. A zero-parameter recalibration that reads only the validation-set prevalence reduced the error to 0.037 to 0.042, with the improvement appearing in every seed.

Fifth, the source of the quality-routing gain lies in the training trajectory, not in inference-time weighting. Forcibly rewriting the router weights back to their fixed values at inference time changed the macro AUROC of the six arms by no more than 3.1×10⁻⁵. The mixing proportions of the backbone routing are approximately constant, and replacing them with uniform values changed only 0.0001. These two interventions show that the module barely acts at inference time, and what it changes is the path the parameters take during training.

Sixth, the sensitivity ranking at fixed specificity depends on the threshold source, and the threshold landing point can be decomposed. The frozen sensitivity of E5, 0.621, did not separate from the 0.637 of E0, whereas the test-matched operating point of 0.760 is clearly the highest. Eighty per cent of the drop of 0.139 comes from the product of excess specificity 0.020 and local slope −5.65. This decomposition turns between-arm stability into a checkable arithmetic relation, and it also shows that reading only the drop yields the ranking opposite to discrimination.

### 5.2 Relationship to prior work

Reti-Pioneer reported that the quality-aware module improved the AUROC for type 2 diabetes and gave a P value from a statistical test. On DR this paper obtained a result in a consistent direction but with smaller magnitude and an interval crossing zero. The difference has three possible sources.

The first is data scale. The original paper used 107730 images and this paper's test set has 640. Back-calculating from the interval width, to detect a difference of the order of 0.002 at 80% power the test set would need to be enlarged by more than an order of magnitude. The second is the source of the quality labels. The original paper used a trained quality module and this paper used sharpness and exposure proxies. Insufficient agreement between the proxies and true quality dilutes the difference that quality routing should bring. The third is the outcome of weight learning. Table 25 shows that the monotone router stayed near its initialisation, which itself indicates that under this training budget and data scale the learnable room of the quality weights was not fully used. The original module has a different structure and may more easily produce solutions with substantive deviation.

An earlier study further divided inferior images into lesion-related and artefact-related categories, and this distinction has a direct implication for the present paper. The quality proxies of this paper look only at sharpness and exposure and have almost no resolving power for lesion-related inferiority. Drusen and abnormal cup-to-disc ratio happen to depend on fine boundaries, and their low AUROC may partly come from this confounding.

A study cited in this paper cautions that single-centre AUROC tends to overestimate transferability when cameras and label systems drift [5]. The results of this paper support a specific version of that caution. On the same batch of images, the macro AUROC varies between 0.896 and 0.934 because of different endpoint sets, and a reader looking at only one number can easily misjudge the system capability. The situation at the operating point is more pronounced, because the same arm on the same test set can report 0.760 or 0.621, the only difference being where the threshold comes from. The four replicates further show that the rankings of these two numbers are not the same.

The location-versus-slope dichotomy given in the calibration review accommodates the results of this paper exactly [12]. The slopes of the multi-task arms are close to 1 and the location deviations are large, belonging to location-type miscalibration. The correct handling of this type of miscalibration is to align the centre endpoint by endpoint, and adjusting the overall sharpness cannot solve the position deviation. The zero-parameter translation given in this paper is the minimal implementation of this principle, without exception across the four replicates.

On reproducibility, the numbers of this paper give a concrete magnitude. Under the setting of frozen backbones and a dozen or so training epochs, two training runs of the same design can differ by 0.010 to 0.020 in macro AUROC. This magnitude is of the same order as the effects that most ablation reports aim to detect. This means that ablation conclusions from a single training run need replication to hold, and the cost of replication under the frozen-backbone setting is not high, because four seeds times six arms can be completed within a day on a single machine.

### 5.3 Why the calibration error takes the form of a logit shift

The worsened calibration of the multi-task arms has a structural explanation. The last layer of the shared head is eight independent linear maps, but they share the same set of fused features. When the prevalences of the eight endpoints differ by an order of magnitude, the fused features are dominated by the high-prevalence endpoints, so the logit scales of the low-prevalence endpoints shift accordingly. A single temperature cannot correct eight shifts at once.

Section 4.3 pushed this inference one step further. We had expected temperature scaling to relieve part of it, and the measurement found that it could not relieve even part. The slopes of the four multi-task arms are between 0.816 and 1.081, indicating that the scores are not flattened as a whole and the problem lies in the centre position. Switching to fitting the temperature on 640 validation images changed the error of E5 from 0.122 to 0.124. Fitting endpoint by endpoint changed E5 from 0.122 to 0.124. Fitting each endpoint's temperature directly on the test labels changed E5 from 0.122 to 0.117, a gain of 0.005. All three controls point to the same conclusion, that the error does not come from the scalar scale. Section 4.3 redid this set of controls on the four seeds and the direction did not change.

As for why the shared head makes the centre deviate from the prevalence, one possible mechanism is the normalisation of the loss. Equation (4) normalises the loss of each sample by its observation count, and the losses of the eight endpoints are added on the same scale. When the prevalences of the eight endpoints differ by an order of magnitude, the high-prevalence endpoints carry more weight in the total loss, the update direction of the shared features is dominated by them, and the heads of the low-prevalence endpoints can only fit their own intercepts on features biased towards the high-prevalence endpoints. This explanation is consistent with the gap structure of Table 15, in which the gap of drusen is positive and that of myopic change is negative, the direction depending on the prevalence position of that endpoint relative to the others.

This explanation has only indirect support. To verify it directly one would need to fix the shared features and only change the loss weights of the endpoints, observing whether the gaps change accordingly. This paper did not perform that experiment, so it can only be written as a mechanism that is consistent with the data, not an established causation.

### 5.4 Why backbone routing both improves and stabilises

E5 is highest in mean and lowest in dispersion, and the two effects appear together, which deserves separate discussion.

One possible explanation is the smoothness brought by the parameterisation. Backbone routing takes a convex combination of the logits of the three slots, with the mixing weights given by a softmax. A convex combination does not itself change the ranking-capability ceiling of any slot, and what it provides is an interpolation space between the three slots. When one slot fails on a certain batch of data, the other two can still support it, and the fused output does not swing violently. This explains the drop in dispersion.

The improvement in mean needs another explanation. All three slots are ImageNet-pretrained, with similar but not identical feature quality. If one slot is stronger on a particular endpoint, a fixed equal-weight average dilutes its advantage. A learnable mixing proportion allows the model to adjust the weights endpoint by endpoint, at the cost of only three extra mixing parameters. This explanation is consistent with the observation of Table 26, in which the mixing proportion barely varies across images but differs between endpoints.

However, Table 26 also gives a counterexample. Replacing the mixing proportion with uniform thirds changed the macro AUROC by only 0.0001. If the advantage really came from endpoint-wise weight adjustment, replacing it with uniform values should bring a visible drop. This contradiction indicates that the gain of E5 more likely comes from the two-layer perceptron changing the training trajectory as extra capacity, and the value of the mixing proportion itself contributes little.

Both explanations point to the same practical conclusion. This layer of parameters is useful, but the mechanism by which it works differs from the design intent. To judge whether a module works as designed, inspecting the learned parameters is not enough, and inference-time substitution experiments are also needed. The uniform-mixture substitution of this paper is the cleanest control, and its result runs counter to the design intent, which is more informative than the parameter values.

### 5.5 Two readings of threshold transfer

The results of Section 4.4 deserve separate discussion because they are the part of this paper most easily misread.

On the same batch of test images, the sensitivity of E5 at 95% specificity can be 0.766 or 0.540, depending on where the threshold comes from. The former is selected on the test set and the latter determined on the validation set. Both numbers are real and their meanings are entirely different. The former answers how well this model can do at most at that operating point, and the latter answers what will be encountered when it is moved to new data.

Reading only the single training run, it is easy to take the gap of 0.226 between the two as evidence that E5 is unstable, on the grounds that it is larger than the other five arms. After four replicates this reading does not hold. The drop mean of E5, 0.139, is indeed the largest among the six arms, but its frozen sensitivity of 0.621 differs from the 0.637 of E0 by only 0.016, positive in two of the four paired runs. A large drop did not translate into a ranking disadvantage, because the drop depends simultaneously on curve steepness and distribution shift.

Taken apart, the great majority of the drop can be explained by two measurable quantities. The first is the amount by which the specificity actually achieved by the frozen threshold on the test set exceeds 0.95, which is +0.020 for E5 and +0.004 to +0.012 for the other five arms. The second is the slope of the ROC at that point, which is −5.65 for E5, the steepest among the six arms. Multiplying the two gives 0.115, the measured drop is 0.139, explaining eighty per cent. The low-FPR pAUC independently supports the same conclusion, with E5 at 0.801 and the differences relative to E2 and E4 positive in all four training runs.

This correction has a concrete implication. When evaluating the sensitivity of a model at a fixed specificity, the threshold source and the distribution shift must be reported together, because reading only the drop yields the opposite ranking. The drop measures the curve shape and distribution consistency, and discrimination measures the height of the curve in the target region. The two happen to be negatively correlated on the data of this paper, and any ranking that uses only one number will mislead.

The source of the excess specificity is also worth stating. The test-set negative mean score of E5 is 0.020 lower than the validation set, the largest and most stable shift among the six arms, with an across-seed standard deviation of only 0.0014. The other five arms lie between −0.013 and −0.017, with standard deviations two to ten times larger. If the negative distribution is translated as a whole by the same amount, the specificity recomputed with the validation threshold differs from the measured value by about 0.011 on average, with a single-run maximum of 0.026. This shows that the shift is an overall translation, that the distribution shape does not change noticeably, and that where the threshold lands can be predicted directly from the mean-score shift.

This phenomenon has a general implication for small-sample evaluation. The validation set of the six experiments is 576 images and the test set 640, both small samples. On small samples, any rule that relies on a fixed quantile will drift because of denominator jitter. When reporting a single operating point without stating the threshold source, the reader cannot tell whether the number is model capability or sampling chance. Therefore Table 20 lists the numbers on both the validation and test sides, Table 21 places the results of the four seeds side by side, and the upper bound of the test-matched operating point is given separately.

One protocol choice needs to be stated. If the threshold were fitted directly on the test set, the resulting sensitivity would reflect an after-the-fact selected upper bound, not the performance of a deployable rule. The thresholds of this paper are all determined on the 576 validation images, frozen and then applied to the test set, and both conventions are listed in Table 20 so that the reader can distinguish model capability from rule deployability.

### 5.6 Interpretation boundary of quality stratification

The results of Section 4.5 are easily misread as the model being more accurate on poor images. The previous text has explained that this is related to the prevalence difference. A further methodological layer is added here.

AUROC is a ranking metric and is insensitive to class proportion, but when positive samples are very few its estimation variance increases markedly. Among the 85 images of the poor tier there are about 7 DR positives, and any ranking fluctuation brings a large AUROC change. Treating the values of this tier as stable conclusions is not appropriate.

A more informative practice is to compare different arms within the same tier. In the poor tier, the 0.953 of E5 and the 0.935 of E2 differ by 0.018, in a direction consistent with the overall macro difference. This suggests that the role of routing is not confined to one quality tier, but only that, because the sample size cannot support a stronger conclusion. To truly test whether routing improves performance on inferior images, one needs to compare enabling and disabling routing on the same batch of images. This paper did this with inference-time clamping, and the result was a probability change of no more than 0.036, see Section 4.5.

### 5.7 Limitations

This paper has eight limitations, arranged in order of importance.

First, the backbones are ImageNet surrogate models. The weights of RETFound and Vision Mamba were not available in the analysis environment of this paper, so absolute performance cannot be compared with the Reti-Pioneer report. All conclusions concern the relative behaviour of components, not the capability of foundation models. Whether the relative ordering of the components remains unchanged after the backbones are replaced with the real weights, this paper cannot answer.

Second, the number of seeds is four. Four replicates suffice to identify differences of the same order as the noise, but not to estimate the across-seed standard deviation precisely, nor to perform a variance test between arms with adequate power. The variance-comparison P value of Table 9 is 0.38 and can serve only as a descriptive reference. To make the dispersion conclusions solid, each arm needs eight or more seeds.

Third, the masked loss played no role on the present data. All eight endpoints of RFMiD are annotated, so the mask does not change the loss value. It is kept in the code as a cross-cohort compatibility design, but this paper cannot provide experimental evidence for it in a partial-label scenario.

Fourth, the quality vector comes from pixel proxies, not a trained quality classifier. This limits the extrapolation of the quality-stratified conclusions and also weakens the comparability with prior quality-aware work. An earlier study cited above distinguishes lesion-related from artefact-related inferiority [8], and the proxies of this paper do not have that resolving power.

Fifth, the reported epoch is selected on the validation set, and the six arms select independently. This gives each arm one chance to pick a favourable epoch, and it is not strictly equivalent to a fixed-epoch comparison. This choice reuses the same rule across the four seeds, so it affects the absolute level and has limited influence on the sign of between-arm differences.

Sixth, the validation and test sets are each about 600 images, so the variance of the operating-point estimates is on the high side. The four replicates give the drop of E5 as 0.139 ± 0.060, and the single value 0.226 lands at the end of the distribution. After the drop is decomposed into excess specificity and local slope, eighty per cent can be explained by two measurable quantities, and the remaining part includes the jitter of the 95% quantile on the validation set. To separate these two parts thoroughly would need a larger held-out set or a cross-fitted operating-point estimate, which this paper did not do.

Seventh, the backbone routing of E5 is approximately a constant mixture at inference time. Table 26 shows that replacing this module with a uniform mixture barely changes the output, indicating that it did not learn an image-varying quality dependence. The quality conditioning is nominally present but was not used by the model. This paper therefore cannot claim that quality-conditioned backbone routing works as designed, and can only say that adding one more layer of parameters brought a reproducible gain and reduced dispersion under this training configuration. To make the quality conditioning truly effective would need a stronger supervision signal, for example raising the weight of an auxiliary quality-label loss, or restricting how far the mixing weights deviate from uniform during training.

Eighth, the absolute sensitivity at 95% specificity is limited by the number of negative samples. Among the 640 test images 516 are negative, and one percentage point of specificity corresponds to about 5 images. The excess specificity of E5, 0.020, involves the determination of only a hundred or so images, and its sampling fluctuation is enough to explain the landing-point difference on a single seed. This paper averaged out this fluctuation with four seeds, and the operating-point conclusions on a single seed still need to be treated with caution.

### 5.8 Practical implications

Within the boundaries above, this paper gives five actionable judgements.

When evaluating components of this kind, the difference from a single training run is insufficient to support a conclusion. Under the frozen-backbone setting, the fluctuation from changing the seed is of the same order as the effects that most ablations aim to detect. The cost of four seeds times six arms is affordable on a single machine, and the difference between doing and not doing it lies in whether the conclusion holds. The most direct set of evidence in this paper is an illustration of exactly this point. E3 minus E2 appeared to support a gain under a single training run, and after replication it fell back to near zero.

If one wants to add a learnable mixture at the backbone level on public multi-disease fundus data, the four-seed replication supports this choice. It is highest in mean, lowest in dispersion, and likewise ahead on the endpoint shared by all six arms. At the same time one should be aware that the source of its gain may have departed from the quality conditioning of the design intent. Inference-time substitution experiments are more informative than inspecting the mixing weights, and if performance is unchanged after the uniform-mixture substitution, attributing the gain to quality lacks a basis.

If the endpoint set includes low-prevalence items, the shared head is feasible, but calibration must be reported separately and the errors of the eight endpoints listed one by one, because one summary number cannot cover the per-endpoint differences. Temperature scaling is insufficient to correct the error brought by the shared head, because the error lies in position and the sharpness of the scores is itself appropriate. The correction that aligns the logit centre endpoint by endpoint needs only the validation-set prevalence, is very cheap to implement and deserves to be a default calibration step. It over-corrects on single-task models, so whether to enable it should be decided by the number of endpoints.

If the screening scenario requires high specificity, the threshold must be recalibrated on held-out data of the target population, and both the frozen and matched conventions reported at the same time. The E5 of this paper has a test-matched operating point sensitivity mean of 0.760, the highest among the six arms, and 0.621 under the frozen threshold, differing from the 0.637 of E0 by only 0.016. The former number shows that its ranking capability is strongest in that region, and the latter shows how much is lost when this threshold is moved to new data. Reading only the former overestimates deployability, and reading only the latter mistakes the threshold landing point for model quality.

When frozen thresholds are converted into utility, the ranking after replication differs from the single run. The PPV mean of E5 is 0.834, the differences relative to E2 and E4 are positive in all four training runs, and the false-alarm count of 2.38 is about sixty per cent of those two arms. The difference in missed cases disappears under replication, positive in two of the four runs with a magnitude of 0.31. If the relative cost of missed cases and referrals is taken as the decision basis, E5 and the other five arms have no distinguishable difference at this operating point, and the landing point of 8.91 missed cases in the single training run belongs to seed fluctuation. Which arm to choose depends on the specific weights of the project, and these weights are determined by the screening workflow and cannot be replaced by model metrics.

---

## 6 Conclusion

This paper tested the effect of three replaceable components in a multi-disease retinal screening framework on RFMiD real fundus pixels with ImageNet surrogate backbones, and used four training replicates to separate design effects from training randomness. The main conclusions are as follows.

1. The multi-task quality-routing gain obtained from a single training run is unstable. The macro AUROC difference of E3 relative to E2 is +0.010 in the main result, and after four replicates the mean is +0.002, positive only twice. The difference of E4 relative to E3 is −0.008 in the main result and −0.002 after four replicates. These two groups do not support treating the monotone constraint as a stable and effective methodological improvement.

2. Quality-conditioned backbone routing is the only component that improved consistently across all replicates. The macro difference is positive in all four replicates with mean +0.014, and on the DR endpoint shared by all six arms the mean is +0.013. The across-seed standard deviation of this arm, 0.0018, is the smallest among the six arms, with a span of 0.004, and the other five arms span 0.0051 to 0.0085.

3. The source of the routing gain lies in the training trajectory, not in inference-time weighting. Forcibly rewriting the router weights back to their fixed values at inference time changed the macro AUROC of the six arms by no more than 3.1×10⁻⁵ and the single-image probability by no more than 0.036. The backbone mixing proportions are approximately constant, and replacing them with uniform values changed the macro AUROC by only 0.0001.

4. The shared multi-label head brings a clear calibration cost, in the nature of a logit position shift. The mean per-disease expected calibration error rose from 0.037 for the single-task arms to 0.117 to 0.143 for the multi-task arms. Temperature scaling increased the error in every seed of all four multi-task arms. The correlation coefficient between the logit centre and the endpoint prevalence is 0.805 to 0.902 and the slope 0.816 to 1.081. A zero-parameter recalibration that reads only the validation-set prevalence reduced the error to 0.037 to 0.042, with the improvement appearing in every seed.

5. The sensitivity ranking at fixed specificity depends on the threshold source. E5 is 0.760 under the test-matched operating point, the highest among the six arms, with the differences relative to E2 to E4 positive in all four runs. Under the frozen convention it is 0.621, differing from the 0.637 of E0 by 0.016, positive in two of the four runs. Eighty per cent of the drop of 0.139 between the two conventions is explained by the product of excess specificity and the local ROC slope at that point, so the drop itself cannot be taken as an indicator of model quality.

6. The conclusions above are bounded by the RFMiD label system, the ImageNet surrogate backbones and the four training seeds. Cross-cohort transfer, real foundation-model weights and more precise dispersion estimates need to be tested separately under conditions with the corresponding data and compute.

---

## 7 Data and Code Availability

RFMiD is available under the licence of its original data descriptor paper. BRSET and ODIR-5K are public datasets, and this paper did not use their images, citing them in the Discussion only as examples of label-vocabulary differences.

The code, configurations, statistical scripts and figure code of this paper are in the public repository https://github.com/Coucou2016/retinal-imaging-methods-public. The repository contains the feature-provenance record, the split files, the per-arm metrics and the checkpoints of the 24 training runs. All results can be rebuilt in order by the scripts listed in the README.md at the repository root, covering the feature cache, the six-arm training, the three seed replicates and all statistics and figure generation.

The feature provenance is released with the repository as a machine-readable manifest that states the actual weight source and substitution reason of the three backbones. This paper contains no patient-identifiable information, and the fundus images used are all content of public datasets. Per-image predictions, statistical intermediates and figure-generation scripts are released together, so that the reader can verify every number in the tables of this paper.

---

## 8 Declarations

**Ethics and informed consent.** This paper uses the three public datasets RFMiD, BRSET and ODIR-5K. All three have described their collection and de-identification procedures in their original papers, and the images contain no patient-identifiable information. This paper collects no new data and touches no original medical records, so no additional ethics approval or informed consent is required.

**Competing interests.** The author declares no financial competing interests related to this paper.

**Author contributions.** The study design, code implementation, statistical analysis, figure production and manuscript writing were completed by the author. The author has read and approved the final manuscript.

**Funding.** This paper received no dedicated research funding.

**Use of generative tools.** Generative writing tools were used for language polishing and format conversion of the manuscript. All numerical results, statistical design and conclusions were checked and confirmed by the author and can be rebuilt from the scripts and intermediate results in the repository.

---

## References

1. Zhou Y, Chia MA, Wagner SK, et al. A foundation model for generalizable disease detection from retinal images. *Nature*. 2023;622:156-163. doi:10.1038/s41586-023-06555-x
2. Zhang X, Li Q, Liang Y, et al. AI framework for multidisease detection via retinal imaging. *Nature Medicine*. 2026;32:2494-2503. doi:10.1038/s41591-026-04359-w
3. Reti-Pioneer reference implementation. GitHub repository. https://github.com/lyhyl/Reti-Pioneer
4. Müller D, Soto-Rey I, Kramer F. Multi-disease detection in retinal imaging based on ensembling heterogeneous deep learning models. *Studies in Health Technology and Informatics*. 2021;281:199-203. doi:10.3233/SHTI210537
5. Matta S, Lamard M, Conze PH, et al. Towards population-independent, multi-disease detection in fundus photographs. *Scientific Reports*. 2023;13:11493. doi:10.1038/s41598-023-38610-y
6. Fu H, Wang B, Shen J, et al. Evaluation of retinal image quality assessment networks in different color-spaces. In: *Medical Image Computing and Computer Assisted Intervention*. 2019:48-56. doi:10.1007/978-3-030-32239-7_6
7. Huang C, Jiang Y, Yang X, et al. Enhancing retinal fundus image quality assessment with Swin-Transformer-based learning across multiple color-spaces. *Translational Vision Science & Technology*. 2024;13:8. doi:10.1167/tvst.13.4.8
8. Shi C, Lee J, Wang G, et al. Assessment of image quality on color fundus retinal images using the automatic retinal image analysis. *Scientific Reports*. 2022;12:10455. doi:10.1038/s41598-022-13919-2
9. Nakayama LF, Restrepo D, Matos J, et al. BRSET: a Brazilian multilabel ophthalmological dataset of retina fundus photos. *PLOS Digital Health*. 2024;3:e0000454. doi:10.1371/journal.pdig.0000454
10. ODIR-5K Grand Challenge dataset documentation. https://odir2019.grand-challenge.org/dataset/
11. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. In: *International Conference on Machine Learning*. 2017:1321-1330. doi:10.48550/arXiv.1706.04599
12. Van Calster B, McLernon DJ, van Smeden M, et al. Calibration: the Achilles heel of predictive analytics. *BMC Medicine*. 2019;17:230. doi:10.1186/s12916-019-1466-7
13. Naeini MP, Cooper GF, Hauskrecht M. Obtaining well calibrated probabilities using Bayesian binning. In: *Proceedings of the AAAI Conference on Artificial Intelligence*. 2015;29:2901-2907. doi:10.1609/aaai.v29i1.9602
14. Platt J. Probabilities for SV machines. In: Smola AJ, Bartlett P, Schölkopf B, Schuurmans D, eds. *Advances in Large-Margin Classifiers*. Cambridge: MIT Press; 2000:61-74. doi:10.7551/mitpress/1113.003.0008
15. Zadrozny B, Elkan C. Transforming classifier scores into accurate multiclass probability estimates. In: *Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 2002:694-699. doi:10.1145/775047.775151
16. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making*. 2006;26:565-574. doi:10.1177/0272989X06295361
17. Zhang J, Mao B, Wang X, et al. RETFound-enhanced community-based fundus disease screening: real-world evidence and decision curve analysis. *npj Digital Medicine*. 2024;7:108. doi:10.1038/s41746-024-01109-5
18. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378. doi:10.1136/bmj-2023-078378
19. Pachade S, Porwal P, Thulkar D, et al. Retinal Fundus Multi-Disease Image Dataset (RFMiD): a dataset for multi-disease detection research. *Data*. 2021;6:14. doi:10.3390/data6020014
20. Brier GW. Verification of forecasts expressed in terms of probability. *Monthly Weather Review*. 1950;78:1-3. doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2
21. Youden WJ. Index for rating diagnostic tests. *Cancer*. 1950;3:32-35. doi:10.1002/1097-0142(1950)3:1<32::AID-CNCR2820030106>3.0.CO;2-3
22. McClish DK. Analyzing a portion of the ROC curve. *Medical Decision Making*. 1989;9:190-195. doi:10.1177/0272989X8900900307
23. Efron B, Tibshirani RJ. *An Introduction to the Bootstrap*. New York: Chapman and Hall; 1993. doi:10.1201/9780429246593
24. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics*. 1988;44:837-845. doi:10.2307/2531595
25. Niculescu-Mizil A, Caruana R. Predicting good probabilities with supervised learning. In: *Proceedings of the 22nd International Conference on Machine Learning*. 2005:625-632. doi:10.1145/1102351.1102430
