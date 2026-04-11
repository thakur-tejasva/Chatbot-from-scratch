# Chatbot from scratch

* made by:- Thakur Tejasva Singh
* Roll No:- 250001072
* branch:- CSE

## Task-1

### Initial attempt with SFT on distillGPT2(82M)

The jupyter notebook of this training is [here](/Task-1/post-training.ipynb). I did the training initailly on the small model and like when using a line directly in shakespear play, it was like generating good, like in default prompt as in the notebook

```
The attention mask and the pad token id were not set. As a consequence, you may observe unexpected behavior. Please pass your input's `attention_mask` to obtain reliable results.
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
The attention mask is not set and cannot be inferred from input because pad token is same as eos token. As a consequence, you may observe unexpected behavior. Please pass your input's `attention_mask` to obtain reliable results.
To be or not to be so gross,
As you are ignorant of what you are or
Not to be so gross, as you are ignorant of what I
Think you are: thus I say, I do believe
That, having grown so gross to so great a degree,
You cannot but have it by that.

First Gentleman:
You cannot, I pray, but your tongue hath got more to it than your tongue
To make you a fool of your stomach
```

but when I tried to give a custom prompt

```powershell
(dsml) PS C:\Users\Lenovo\projects\ML learning\Cynaptics Induction\Chatbot from scratch\Task-1> python iniRun.py
Loading weights: 100%|███████████████████████████████████████████████████████████████| 76/76 [00:00<00:00, 3784.08it/s]
Do you want a custom initial prompt? (y/[n]) n
Life's but a walking shadow, a poor player / That struts and frets his hour upon the stage / And then is heard no more.
O, where now, in this world and in the world,
I play the devil, as he is my soul's image:
I am a Christian gentleman, and so old am I:
What is the time of this play, and how long it lasts,
When the time is well spent.

LUCIO:
That's a very tedious time, and very tedious.


DUKE VINCENTIO:
My good lord, you'll tell it again; and that's well.


LUCIO:
I'll have it not, my lord.
I'll have it not:
When you do make confession, you shall find
A man here most apt to the purpose.


LUCIO:
I cannot remember; for I cannot remember it very well:
'Tis a very tedious time.

DUKE VINCENTIO:
It is; and that's yet you shall find no man in the purpose.

DUKE VINCENTIO:
When you have been a stranger to the purpose, I'll forget it very well:
I know how to the purpose.

DUKE VINCENTIO:
I have been a stranger to the purpose, I know how to the purpose.

DUKE VINCENTIO:
I cannot remember; for I cannot remember, for I cannot remember, for I never remember it very well.


DUKE VINCENTIO:
When you have been a stranger to the purpose, I know how to the purpose.


LUCIO:
It is: and that's too tedious to the purpose.


DUKE VINCENTIO:
I cannot remember; for I cannot remember; for it is: and so long is tedious: for myself I must not remember it is tedious to the purpose!
Your body must forget it not live.
Your mind must not live.
Your mind must not, for it is tedious to the purpose.

DUKE VINCENTIO:
O, that's too tedious to the purpose.


LUCIO:
It is; and that's too tedious to the purpose.


DUKE VINCENTIO:
O, I know how to the purpose.


DUKE VINCENTIO:
No, my good lord.

DU
```
it like a little irreleveant, so like I concluded it was due to the small size of the model and I was intiatially fearful of a big model because I had GTX 1650 with 4GB VRAM, so like I thiugh idk a larger will be able to infer of not, maybe I thought that GPT2 was old so I switched to a newer
#### failed attempt with SFT on Pythia-70M

This was also a failure, like that was also, poor, so my suspicion that the model size was the issue,
notebook for this training is [here](/Task-1(Improved)(Failed)/fine_tuning.ipynb) so that was a utter failiure and not an improvement

### Training on **TinyLlama (1.1B)** for improved results with PEFT

here I used TinyLlama (base (Intermediate) version not chatbot version), but as the model was too big, I used PEFT in training, that is a adapter layer over base model beacue SFT of the whole model was too computationally expensive, the training notebook is [here](/Task-1(Improved)/post_training(QLora).ipynb), I trained in google colab with a Tesla T4 GPU, and the results were much better

what I also did was intrduce a pre-prompt, the thing is the base model would also have learned something about the shakespere and that can also be utilised and will be further improved by the adapter layer.

> [!NOTE]
> The output was good without the pre-prompt as well, but wityh pre prompt got the pumctuation and wild card inputs like modern intergrations and all even better, also like pre prompts is used all the time in coding agents like you can expplore claude code leak pre prompts or in vs code agent settings, so like this is not cheating

>[!NOTE]
> Also like merged script there too, like the reason was that at each run instance, I would have had to download the model from huggingface and then attach the locally saved adapter model, and this was like not ideal for rapid local running and all, and also offline running, so like I merged the model and adapter layer and then saved it, so that I can just load the merged model and run it locally without internet and all

I trained for 3 epochs and the results were like this,

for a default input, a line `"To be, or not to be: that is the question:\n"`

```
To be, or not to be: that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them? To die, to sleep;
No more; and by a sleep to say we end the pain:
It seems to me rather Punishment than Death:
The pestilent plague, I call'd it, if heaven had not need
Of sparing us our youthful years for his use.
But now I know why my heart so tenderly bleeds:
My love, my darling, my only friend,
That should have made this bitter grief so sweet!
So fair was she when she died! So sweet her smile!
How could I think on't but with tears?
What shall I do, what shall I do? O, how can I go?
I am too late, too late to do anything!
Were I, poor fool, to lose my life again,
I would not lament it at all; I would
Come back again, and live till I were forty;
For then I would do as much as ever did.
O, dearest death, thou wilt not let me stay!
Thou art not yet my master; thou hast not begun;
Thy power I must obey. The last time, I pray thee,
...
He's dead; he's dead, and gone to hell.

HAMLET:
Ah, noble liege, is he dead or alive?
```


and for a custom input `Science is what but a revelation of god's mechanisms`, like outside play context, it was like

```powershell
PS C:\Users\Lenovo\projects\ML learning\Cynaptics Induction\Chatbot from scratch\Task-1(Improved)> conda activate dsml
(dsml) PS C:\Users\Lenovo\projects\ML learning\Cynaptics Induction\Chatbot from scratch\Task-1(Improved)> python run_local.py
Loading model from: model\Task-1-Model-Merged
Loading weights: 100%|███████████████████████████████████████████████████████████████| 201/201 [00:03<00:00, 58.65it/s]
Use default continuation prompt? [Y]/n: n
Enter custom continuation prompt: Science is what but a revelation of god's mechanisms

=== Generated Text ===

Science is what but a revelation of god's mechanisms
Is made to the understanding; not only to man,
But to every creature that moves or breathes:
For it is our nature to be creatures,
And not only creatures, but creatours too:
Which means that we are partakers with God
In his creation, for all things have been
His workmanship, and so are made by him.
This is what I do know, and this alone,
That nature hath no other end than this:
To move us, to keep us, to feed us, to breed us
In such manner as we may be good servants
Of our own selfish wills: for that nature
Must needs serve her own master; and if she
Doth not, then must she perish.

CAPULET:
Amen!

BENVIO:
Thy excellency knows well that there is more than one
Kind of life, besides that which doth go on here
On earth: and therefore we say the most excellent
Of them all is the eternal blessedness
Of heavenly bodies, which, when they are dead,
Are never to come again into being
Either in this world or any other.

CASTO:
What, my lord?

BANSO:
We are ready to speak:
If you please, my liege, your grace shall hear.

KING LUCIUS:
Pray, sit down, and be seated.

First Citizen:
I am very glad to see you, noble king:
Your majesty has been so long absent;
You must need some entertainment:
And though the business be small, yet we will
Rush up our counters, and make our best show.

Second Citizen: Our Lord's son, your majesty,
Had he not some business at home?

King Lucius:
He had some; but, thank God, was not gone out.
Now, sirs, wherefore should we linger now?

First CITIZEN:
Why, your majesties, we have had a great deal
Of news from Italy, and we would fain inform
You with our reports:
For, indeed, the people of Rome, who are sober,
Have taken heart of late, and their hearts are

======================

Menu Options:
1. Continue generating from this text
2. Restart with a new prompt
3. Exit
Select an option (1/2/3): 3
Exiting...
```


So like this was not overfit and was giving good output in shakesperean style so I was satisfied. And considered it a sucess a larger base model did help here and was able to infer locally in mt GTX 1650 mobile and like took some 2.2 GB VRAM in infernce, so like It was running locally, also like OpenAI stopped relesing parameters publicly since GPT-2 in 2019 and that was even bbefpr 1st version of chatgpt, GPT 3.5, so live very old llama still released publicly was a good option, like tinlyllama is from 2023 end so more recent also

```powershell
PS C:\Users\Lenovo> nvidia-smi
Sat Apr 11 18:16:47 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.97                 Driver Version: 595.97         CUDA Version: 13.2     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce GTX 1650      WDDM  |   00000000:01:00.0 Off |                  N/A |
| N/A   55C    P0             41W /   50W |    2219MiB /   4096MiB |     52%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            9324      C   ...naconda3\envs\dsml\python.exe      N/A      |
+-----------------------------------------------------------------------------------------+
```