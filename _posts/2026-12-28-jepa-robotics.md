---
layout: distill
title: "JEPA's Bias Toward the Background, and How to Counter It"
description: "On robot videos, JEPA latches onto stable, easy-to-predict background features and loses information about the robot and the objects it handles. Adding a reconstruction or inverse dynamics term brings that information back."
date: 2026-12-28
permalink: /blog/2026/jepa-robotics/
published: true
tags: ["SSL", "World Model", "Robotics"]
citation: false
bibliography: 2026-12-28-jepa-robotics.bib
related_posts: false
comments: false
authors:
  - name: Hugues Van Assel
    url: "https://huguesva.github.io/"
---

<link rel="stylesheet" href="{{ '/assets/css/site.css' | relative_url }}">
<link rel="stylesheet" href="{{ '/assets/css/jepa-robotics.css' | relative_url }}">

A robot planning its next move does not need to predict every pixel of its camera feed. World models instead learn a compact representation and predict how it evolves, and the training objective decides which features that representation keeps. In [Feature Selection in World Models: A Spectral View]({{ '/blog/2026/world-models/' | relative_url }}), we made this choice explicit in a linear-Gaussian setting and found that **“JEPA favors highly predictable modes”**: the JEPA loss trains an encoder to produce features that are easy to predict from one time step to the next. Reconstruction objectives, such as that of a variational autoencoder, instead favor high-variance features<d-cite key="vanassel2025je"></d-cite>.

**Predictability is easy to game on real robot videos.** We show that when JEPA trains on demonstrations from a single kitchen environment, much of its attention goes to the background: counters and cabinets that stay almost unchanged while the hand and object move. Lighting and camera placement make the background differ from one recording to the next, which spreads the embeddings as JEPA's anti-collapse term requires, while it stays nearly constant within a recording, which minimizes the prediction loss. The encoder therefore selects these stable features. This is the stable-token failure mode of [our previous post]({{ '/blog/2026/world-models/' | relative_url }}), where a single colored patch that changed only between episodes was enough to break planning, and an instance of JEPA's focus on slow features<d-cite key="sobal2022jepa"></d-cite>. Here the whole background plays the role of that token, and it carries little information about the task.

We start from that observation, then add a reconstruction term or an inverse dynamics term to the JEPA objective, or mask part of its input, and measure what changes. Throughout, we check two things: where the encoder attends, and how much information about the object and the gripper a probe can read from its features. Our key findings can be summarized as follows.

- Trained on one kitchen environment, a small temporal JEPA attends more to the static background and away from the moving robot arm and the objects it handles.
- Adding a reconstruction term or an inverse dynamics term, alone or with context masking, flattens that attention bias and raises the object and gripper readouts in nearly every seed pair. Context masking alone flattens the attention but recovers the object in only three of five seeds.
- Fine-tuning a pretrained DINO encoder with JEPA produces the same shift: attention moves from the arm and objects to the background, and the gripper readout drops sharply.

The code for all experiments and figures is available in the [accompanying repository](https://github.com/huguesva/jepa-robotics-blog-reproduction).

## 1. Why vanilla JEPA takes the background shortcut

We train a small vision transformer (ViT-tiny/16)<d-cite key="dosovitskiy2021vit"></d-cite> as the visual encoder on 384 robot demonstrations from one kitchen environment in DROID<d-cite key="khazatsky2024droid"></d-cite>. Given three context frames, our temporal JEPA predicts the embedding of a future frame, and a SIGReg term<d-cite key="balestriero2025lejepa"></d-cite> regularizes the embeddings. Our setting can be seen as a simplified pooled JEPA<d-cite key="assran2023ijepa"></d-cite>: the encoder summarizes each frame in a single embedding, read from its CLS token, a learned token that attends to all image patches.

The comparison is a variational autoencoder (VAE), which reconstructs the current frame through a stochastic latent representation<d-cite key="kingma2014autoencoding"></d-cite>. It shares JEPA's encoder architecture, training demonstrations and step count.

<figure class="jepa-comparison">
<img id="jepa-example" src="{{ '/assets/img/blog-jepa-robotics/comparison-vae.gif' | relative_url }}" width="768" height="536" alt="Three held-out kitchen demonstrations: video, JEPA attention and VAE attention">
<figcaption><strong>Figure 1.</strong> Three held-out demonstrations from the training kitchen, after 30,000 training steps. Bright regions receive more attention, on a scale shared by every overlay in this post.</figcaption>
</figure>

### The JEPA loss

Let $$\mathbf x_k$$ be a video frame and $$\mathbf z_k=f^{\mathrm{enc}}_\theta(\mathbf x_k)\in\mathbb R^d$$ its learned embedding. A causal predictor $$f^{\mathrm{pred}}_\phi$$ uses the embeddings seen so far to predict the next one:

<div class="model-objective" markdown="1">

$$
\begin{aligned}
\widehat{\mathbf z}_{k+1} &= f^{\mathrm{pred}}_\phi(\mathbf z_{\leq k}),\\
\mathcal L_{\mathrm{JEPA}}
&=\frac{1}{d}\,\mathbb E\!\left[\|\widehat{\mathbf z}_{k+1}-\mathbf z_{k+1}\|_2^2\right]
+\lambda_{\mathrm{SIG}}\,\mathcal R_{\mathrm{SIGReg}}.
\end{aligned}
$$

</div>

The first term is the prediction error. The second, weighted by $$\lambda_{\mathrm{SIG}}$$, pushes the embeddings toward a spread-out, isotropic Gaussian, which rules out the trivial solution where every image gets the same embedding. Gradients flow through both the prediction and its target, frames are about 0.27 seconds apart, and the predictor sees no recorded actions.

**The prediction target is learned too, so the encoder can make prediction easy by choosing what to represent.** In a single kitchen environment, the static background is far easier to predict than the hand or the object. SIGReg, like the other anti-collapse terms used with JEPA, such as the variance and covariance terms of VICReg<d-cite key="bardes2022vicreg"></d-cite> or entropy-based regularizers, only asks the embeddings to spread out and leaves open which visual content carries that spread. Slowly varying appearance, such as lighting or camera placement across sessions, satisfies it while staying almost perfectly predictable. This is the bias toward slow features that we found in the linear-Gaussian model of the previous post and that Sobal et al. observed in JEPAs trained on synthetic videos<d-cite key="sobal2022jepa"></d-cite>, and the principle that slow feature analysis uses on purpose<d-cite key="wiskott2002slow"></d-cite>. The VAE, which favors high-variance content, should instead follow the moving arm.

Figure 1 fits this picture: JEPA attends to stationary surfaces, while the VAE attends to the arm. To quantify it, we split each frame into moving pixels, whose brightness changes within 0.27 seconds (mostly the arm and the objects it handles), and static pixels. Our contrast is the log₂ ratio of attention per unit area on moving versus static pixels, so 0 means no preference and −1 means half as much attention on moving pixels. Because the arm tends to occupy the same image region, we subtract the score of each model's average attention map, so the contrast measures how attention reacts to the content of each frame.

**Every JEPA seed looks away from moving pixels**, which receive on average about three times less attention per unit area than static ones, while the VAE favors them. In an exploratory experiment in this kitchen, the bias also grows when JEPA predicts further ahead, where the hand is harder to predict, and a matched reconstruction model is unaffected, which is consistent with the shortcut hypothesis.

To check what the features retain, we freeze each encoder and train a small attention-based probe to read out **the position of the manipulated object and of the gripper** from a single frame. We score it on held-out episodes with R², where 0 means no better than guessing the average position and 1 means a perfect readout. For the object, we keep only frames where it is away from the gripper, so that locating the hand is not enough.

<figure class="jepa-comparison">
<img src="{{ '/assets/img/blog-jepa-robotics/results-jepa-vae.png' | relative_url }}" width="2039" height="470" alt="Dot plot per training seed for JEPA and the VAE: attention contrast on moving pixels, object-position R-squared and gripper-position R-squared" loading="lazy">
<figcaption><strong>Figure 2.</strong> JEPA and the VAE on the training kitchen, five training seeds each. Each dot is one seed; the black bar and the number give the mean, and the band spans one standard deviation.</figcaption>
</figure>

**JEPA keeps half as much object information as the VAE**, which beats it in 22 of 25 seed pairs. For the gripper, the VAE is ahead on average but varies too much across seeds for a clear separation.

## 2. Countering the bias with terms that guide feature selection

We now keep the JEPA objective and add terms that steer which features the encoder keeps.

### Reconstruction term

We keep JEPA's latent prediction and add a reconstruction term. A pixel decoder $$f^{\mathrm{dec}}_\omega$$ reconstructs the next frame from the predicted embedding and the current frame from its own embedding:

<div class="model-objective" markdown="1">

$$
\begin{aligned}
\mathcal L_{\mathrm{rec}}
&=\frac{1}{P}\,\mathbb E\big[\|f^{\mathrm{dec}}_\omega(\widehat{\mathbf z}_{k+1})-\mathbf x_{k+1}\|_2^2\big]\\
&\quad+\frac{1}{P}\,\mathbb E\big[\|f^{\mathrm{dec}}_\omega(\mathbf z_k)-\mathbf x_k\|_2^2\big],\\
\mathcal L_{\mathrm{total}}
&=\mathcal L_{\mathrm{JEPA}}+\lambda_{\mathrm{rec}}\,\mathcal L_{\mathrm{rec}}.
\end{aligned}
$$

</div>

Here $$P$$ is the number of pixel values per frame, and $$\lambda_{\mathrm{rec}}$$ sets the strength of the reconstruction term. This deterministic decoder is distinct from the VAE used above.

The reconstruction term makes the representation accountable for visible details. Reconstruction objectives such as the VAE capture high-variance features better than joint-embedding objectives<d-cite key="vanassel2025je"></d-cite>, and within a demonstration, the arm and the objects are what changes. In our runs the term largely removes the moving-region avoidance and improves both readouts. It retains visible details without specifying which of them a controller needs, which is why methods such as Embed to Control add explicit latent dynamics structure to a variational model<d-cite key="watter2015embed"></d-cite>.

### Inverse dynamics term

An inverse dynamics model takes the states before and after a transition and predicts the action that connects them. We add a small head that receives the embeddings of two consecutive frames and predicts the command the robot executed between them. Background features barely change between the two frames, so they reveal almost nothing about the action, whereas the arm and the gripper do. To predict the action, the encoder has to keep them.

We write $$\mathbf a_k\in\mathbb R^7$$ for the recorded command between the two frames (six Cartesian velocity components and one gripper command, averaged over the interval and standardized) and train the head $$f^{\mathrm{inv}}_\psi$$ jointly with the encoder and the predictor, with weight $$\lambda_{\mathrm{inv}}$$:

<div class="model-objective" markdown="1">

$$
\begin{aligned}
\widehat{\mathbf a}_k &= f^{\mathrm{inv}}_\psi(\mathbf z_k,\mathbf z_{k+1}),\\
\mathcal L_{\mathrm{total}}
&=\mathcal L_{\mathrm{JEPA}}+\frac{\lambda_{\mathrm{inv}}}{7}\,\mathbb E\!\left[\|\widehat{\mathbf a}_k-\mathbf a_k\|_2^2\right].
\end{aligned}
$$

</div>

The actions serve only as training labels for this head: they never enter the encoder or the JEPA predictor, so the representation is still evaluated from images alone. Inverse models have a long history in control and motor learning<d-cite key="lynch2017modern,slotine1987adaptive,kawato1987hierarchical,jordan1992forward"></d-cite>. Closer to our use, they have shaped visual features for robot poking<d-cite key="agrawal2016poking"></d-cite> and curiosity-driven exploration<d-cite key="pathak2017curiosity"></d-cite>.

<figure class="jepa-comparison">
<img src="{{ '/assets/img/blog-jepa-robotics/recovery-losses.gif' | relative_url }}" width="1024" height="536" alt="The same three kitchen demonstrations: video, JEPA, JEPA with a reconstruction term, and JEPA with an inverse dynamics term" loading="lazy">
<figcaption><strong>Figure 3.</strong> Adding a reconstruction term or an inverse dynamics term changes JEPA's attention on the same held-out demonstrations (same color scale as Figure 1).</figcaption>
</figure>

### Context masking

We also mask half of the context patches during training. Corrupting the input is the idea behind denoising autoencoders<d-cite key="vincent2008denoising"></d-cite>, and masking image patches is central to MAE<d-cite key="he2022mae"></d-cite>. Our intervention keeps the temporal latent-prediction target: only the context frames are masked, while target embeddings and the inverse branch see clean frames.

Context masking flattens the attention bias in every seed. Combined with the inverse dynamics term, it gives the most consistent recipe in our runs: none of its five seeds trained unstably or scored low.

<figure class="jepa-comparison">
<img src="{{ '/assets/img/blog-jepa-robotics/recovery-masking.gif' | relative_url }}" width="1024" height="556" alt="The same three kitchen demonstrations: video, JEPA, JEPA with context masking, and JEPA with context masking and an inverse dynamics term" loading="lazy">
<figcaption><strong>Figure 4.</strong> Context masking, alone and with the inverse dynamics term, on the same demonstrations and color scale. Patches are hidden only during training; the animations show attention on complete frames.</figcaption>
</figure>

### How much object and gripper information remains?

Figure 5 summarizes the from-scratch runs on 26 held-out episodes from the training kitchen. Each recipe is trained with five independent seeds.

<figure class="jepa-comparison">
<img src="{{ '/assets/img/blog-jepa-robotics/results-kitchen.png' | relative_url }}" width="2039" height="980" alt="Dot plot per training seed for six recipes: attention contrast on moving pixels, object-position R-squared and gripper-position R-squared" loading="lazy">
<figcaption><strong>Figure 5.</strong> All from-scratch runs on the training kitchen. Each dot is one training seed; the black bar and the number give the mean over seeds, and the band spans one standard deviation. The hollow dot marks the failed inverse dynamics run, which is excluded from the means. Orange: JEPA; gray: VAE; blue: JEPA with an added term.</figcaption>
</figure>

One of the 30 runs fails outright: an inverse dynamics seed whose training was unstable, and whose object and gripper probes both score below zero, that is, worse than predicting the average position. We exclude it from the means, a choice made after seeing the results; including it gives an object readout of 0.10 for the inverse dynamics term. A VAE seed that trained normally failed in the same way, and we replaced it with a new seed.

**Vanilla JEPA retains the least object information of the six recipes.** The reconstruction term, the inverse dynamics term and its combination with context masking raise both the object and the gripper readouts above JEPA's in nearly every seed pair. The two recipes with the inverse dynamics term, whose training signal comes from the robot's motion, read out the gripper best. Context masking alone is less reliable: three of its seeds match the other recipes, two fall inside the JEPA range with identical configurations, and its gripper readout stays at JEPA's level.

## 3. Fine-tuning DINO with JEPA

So far the encoders started from scratch on one kitchen environment. Trained from scratch on the full DROID selection (about 9,000 demonstrations), our small JEPA and pixel-prediction models barely encode the gripper position, so at this scale we start from a pretrained encoder instead. We initialize a ViT-small/16 from the public DINO checkpoint<d-cite key="caron2021dino"></d-cite>, whose attention follows the arm and the objects, and fine-tune it with the JEPA objective on the full selection. The encoder is frozen for the first 5,000 steps while the predictor adapts, then trained to step 30,000, with five fine-tuning seeds from the same checkpoint.

Our object labels come from segmentation masks that need a hand-written object name and a visual check for every episode, so we only made them for the held-out kitchen episodes. The gripper position, in contrast, follows from the robot's recorded end-effector position and the camera calibration in every DROID episode. We therefore read out the gripper's 3D position with the same kind of probe, on held-out recording sessions.

<figure class="jepa-comparison">
<img src="{{ '/assets/img/blog-jepa-robotics/dino-warmstart.gif' | relative_url }}" width="768" height="536" alt="Three held-out DROID sessions: video, pretrained DINO attention, and attention after JEPA fine-tuning" loading="lazy">
<figcaption><strong>Figure 6.</strong> Three held-out DROID sessions. Pretrained DINO attends to the arm and the objects. After JEPA fine-tuning, attention gathers at the bottom of the frame, on the floor and the table edges. The arm moves in the upper part of these images, so the bottom changes the least during a demonstration.</figcaption>
</figure>

<figure class="jepa-comparison">
<img src="{{ '/assets/img/blog-jepa-robotics/results-dino.png' | relative_url }}" width="2039" height="470" alt="Dot plot: attention contrast and gripper-position R-squared for pretrained DINO and after JEPA fine-tuning" loading="lazy">
<figcaption><strong>Figure 7.</strong> Fine-tuning DINO with JEPA on the full DROID selection. Orange dots are the five fine-tuning seeds; gray dots are repeated probe fits on the pretrained checkpoint. The black bar and the number give the mean.</figcaption>
</figure>

JEPA fine-tuning moves the attention away from moving content. Pretrained DINO favors moving pixels, while every fine-tuned seed favors the static background. The gripper readout falls accordingly, from 0.45 to 0.18, in every seed. This is the shift we saw in the kitchen: the JEPA objective pulls the representation away from the high-variance content, the moving arm and objects, toward the predictable background.

After the encoder is unfrozen, the JEPA loss on held-out sessions falls about tenfold, the prediction error also falls on scenes never seen in training, the embeddings end up well spread out, and no run diverges. The gripper readout, in contrast, collapses right after unfreezing and recovers only slightly while the JEPA loss keeps improving.

The encoder minimizes the JEPA loss well and still loses much of the robot information that DINO started with.

## Conclusion

The JEPA loss keeps the features that are easiest to predict. In robot videos, many of them belong to a background that matters little for manipulation. Extra terms can counter this bias, for instance an inverse dynamics loss, a standard tool in control that leads the encoder to keep what the robot's actions change<d-cite key="islam2023acro,cui2024dynamo"></d-cite>.

**JEPA is not a universal objective.** Before choosing it, it is worth checking which features are predictable in the data and whether the task needs them. When the most useful content is also the content that changes fastest, as in manipulation, it is better to start from an objective whose bias matches the task than to correct JEPA with extra terms. Our previous post, [Feature Selection in World Models: A Spectral View]({{ '/blog/2026/world-models/' | relative_url }}), compares five world-model objectives and the features each one keeps.

Configurations, training and evaluation code, and the scripts that produce every figure are in the [accompanying repository](https://github.com/huguesva/jepa-robotics-blog-reproduction).

## Cite This Post

If you find this post useful, please consider citing it as:

Van Assel, Hugues (2026). _JEPA's Bias Toward the Background, and How to Counter It_. Blog post.

{% raw %}
```bibtex
@misc{vanassel2026background,
  author = {Van Assel, Hugues},
  title  = {{JEPA}'s Bias Toward the Background, and How to Counter It},
  year   = {2026},
  url    = {https://huguesva.github.io/blog/2026/jepa-robotics/},
  note   = {Blog post}
}
```
{% endraw %}
