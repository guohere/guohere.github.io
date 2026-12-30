---
title: 'From Learning with AI to Learning from YouTube: My Recent Robotics Study Notes'
titleDe: 'Vom Lernen mit KI zum Lernen über YouTube: Meine aktuellen Robotik-Notizen'
description: 'How I have been learning new AI domains like robotics by building fast MVPs with SWE agents on Colab, and how watching real-world robotics factory visits on YouTube pushed me to think about underspecified prompts, edge vs. cloud trade-offs, and World Action Models.'
descriptionDe: 'Wie ich mir neue KI-Gebiete wie Robotik mit schnellen MVPs und Coding-Agents auf Colab erarbeite, und wie echte Robotik-Fabrikbesuche auf YouTube meinen Blick auf ungenaue Befehle, Edge-vs.-Cloud-Abwägungen und World Action Models verändert haben.'
pubDate: 2026-12-30
category: 'Robotics'
tags: ['Robotics', 'VLA', 'World Action Models', 'AI Learning', 'Reflection']
featured: false
---

Recently, my way of learning a new AI topic, especially **robotics**, has changed a lot.

Because software engineering (SWE) agents have gotten so capable, I no longer start by spending weeks reading every implementation detail before touching code. Instead, I come up with an interesting project idea, co-design the plan with an agent, and let the agent handle most of the scaffolding so I can get a working MVP in just a few days (like my [VLA Quarry Benchmark](/blog/vla-quarry-benchmark/) and [visual representation probing lab](/blog/visual-representation-learning-convnext-dinov2-siglip2/)).

Learning by building fast prototypes like this works really well. Since I am mostly working on Google Colab GPUs, I stick to small models. What I actually enjoy most is not chasing a perfect benchmark score, but finding **where a model breaks**, testing its boundaries on a specific domain, and comparing different model families to see what differences truly come from their architectures.

---

## From Simulation Demos to Watching Real Robots on YouTube

Even though building quick projects teaches a lot, most of my own experiments are still simulations and controlled demos. Naturally, I started wondering how state-of-the-art robotics models actually hold up in the real world.

One day, I started watching YouTube videos of people visiting frontier AI labs, robotics startups, and real robotics factories. Seeing today’s best robots operate outside polished promo clips was a huge reality check. Even at the frontier, real-world robotics still faces very obvious physical and reasoning challenges:

- **Delicate and deformable objects are brutal for standard grippers.** Most robot arms still rely on simple grippers. In real demos, you see a gripper grab a grape and crush it into juice, or break a piece of toast even when it technically finishes the task. With cloth, a robot might manage to pick it up, but in an awkward way that looks nothing like how a human naturally handles fabric.
- **Simple human instructions leave too much room for error.** People tend to give high-level prompts like *"pick up the apple and put it in the blue basket."* For a robot, that is nowhere near specific enough. Exactly *where* to grasp an object and *how* to place it makes a huge difference for the next step, especially in **long-horizon tasks**.

---

## Thinking Through Fixes: Better Instructions, Edge vs. Cloud, and World Action Models

Watching those failure cases got me thinking about what is actually missing in the stack.

One natural idea is adding a **foundation instruction-refinement layer** between the human and the robot. Instead of feeding a vague command straight into a low-level policy, a stronger reasoning model translates it into detailed, common-sense instructions: for example, turning *"grab the cup"* into *"grasp the cup by its handle rather than the rim people drink from."* More precise grounding like that should meaningfully raise task success rates.

Of course, that immediately runs into a classic systems trade-off: **should that reasoning model run on-board the robot or in the cloud?** Running it in the cloud gives you higher accuracy and stronger common sense, but adds network latency and reliability risks. Running it on-board keeps latency low, but forces smaller, weaker models.

And even if you solve instruction refinement, **generalization in the physical 3D world** is still genuinely hard. Current Vision-Language-Action (VLA) models still struggle to understand 3D contact physics and predict what happens next when they interact with unseen objects. That realization is what just led me to start reading up on **World Action Models (WAMs)**, which try to model how the physical world evolves rather than only mapping pixels directly to actions.

Putting both habits together, building quick small-model experiments with AI agents and watching unedited real-world demos on YouTube, has been the fastest way for me to see both what works in code and what is still unsolved on real hardware.
