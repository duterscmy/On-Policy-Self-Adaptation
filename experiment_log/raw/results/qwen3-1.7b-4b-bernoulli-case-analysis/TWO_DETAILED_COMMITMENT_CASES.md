# Two detailed matched-prefix Bernoulli OPD cases

## Shared problem

> Let triangle ABC have incenter I and circumcenter O with IA perpendicular
> to OI, circumradius 13, and inradius 6. Find AB times AC.

Ground truth: `468`.

Base's saved rollout is wrong and ends at `7248`. The two cases below use two
different cuts in that same Base rollout. All token probabilities are
teacher-forced on the exact Base token sequence, so Base, Teacher, Vanilla, and
Bernoulli see identical prefixes.

For a Teacher-opposed sampled token, the reported suppression proxies are

```text
Vanilla:   (log pBase - log pTeacher) * (1 - pBase)
Bernoulli: pBase - pTeacher
```

They are objective-level sampled-logit gradient proxies, not reconstructed
historical parameter gradients. A zero in a suppression column means the
Teacher does not oppose that sampled token at that prefix.

The continuations use temperature 0.7, top-p 0.8, top-k 20, and a 32,768-token
maximum. The selected Vanilla and Bernoulli examples use the same prefix and
sampler settings, but different seeds: the available Vanilla control is seed
8200, while the shortest clear correct Bernoulli samples are selected from the
128-seed runs.

---

## Case 1: recover immediately after the reversed Pythagorean relation

Cut: response position 1192, immediately before `### Step 7`.

Bernoulli outcome over 128 seeds: **28 correct (21.875%)**.

### Compressed Base rollout

```text
We are given a triangle ABC with incenter I, circumcenter O,
IA perpendicular to OI, R=13, and r=6. We need AB*AC.

...

There is a known result in triangle geometry that if IA is perpendicular
to OI, then:

    IA^2 = IO^2 + OA^2

This is a Pythagorean theorem in triangle IAO, with angle AIO=90 degrees.

So:

    IA^2 = IO^2 + OA^2

Let's use this identity.

... [cut immediately before "### Step 7"] ...

... Base later derives bc=7248 ...

Final Answer: 7248
```

This relation is false: the right angle is at `I`, so `OA` is the hypotenuse
and the correct relation is `IA^2 + IO^2 = OA^2`.

### Token-aligned evidence

The formula tokens themselves are included to prevent cherry-picking. They show
that the Teacher also assigns almost unit probability to most tokens once the
formula prefix is forced. The clean geometry effect is at position 1192: whether
to accept the false relation and begin the next numbered step.

| Pos. | Token | pBase | pTeacher | Vanilla suppression | Bernoulli suppression | Bern/Van | pVanilla | pBernoulli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|1171|`IA`|0.998554|0.998242|4.52e-7|0.000313|691x|0.999819|0.930726|
|1172|`^`|0.997425|1.000000|0|0|--|0.999992|0.985774|
|1173|`2`|1.000000|1.000000|0|0|--|1.000000|0.999996|
|1174|` =`|0.996824|0.999664|0|0|--|0.999290|0.939585|
|1175|` IO`|0.997634|0.999436|0|0|--|0.999842|0.951216|
|1176|`^`|1.000000|1.000000|0|0|--|1.000000|0.999936|
|1177|`2`|1.000000|1.000000|0|0|--|1.000000|0.999992|
|1178|` +`|1.000000|1.000000|0|0|--|1.000000|0.999821|
|1179|` OA`|0.998241|0.999491|0|0|--|0.994717|0.916120|
|1180|`^`|1.000000|1.000000|0|0|--|1.000000|0.999925|
|1181|`2`|1.000000|1.000000|0|0|--|1.000000|0.999993|
|1182|newline|0.437711|0.998226|0|0|--|0.268845|0.521033|
|1183|`$$`|0.777297|0.999994|0|0|--|0.962673|0.754796|
|1184|blank line|0.999819|1.000000|0|0|--|0.999983|0.990016|
|1185|`Let`|0.242709|0.007651|2.618010|0.235058|0.09x|0.036365|0.102869|
|1186|`'s`|0.994074|0.961808|0.000196|0.032266|165x|0.968116|0.844510|
|1187|` use`|0.209010|0.312235|0|0|--|0.033594|0.111979|
|1188|` this`|0.841066|0.675690|0.034796|0.165376|4.75x|0.849962|0.616024|
|1189|` identity`|0.150430|0.003345|3.233530|0.147086|0.05x|0.100075|0.166117|
|1190|period + blank line|0.820620|0.956095|0|0|--|0.951191|0.757933|
|1191|section separator|0.440237|0.027654|1.549160|0.412582|0.27x|0.080466|0.051427|
|**1192**|**`###`**|**0.999685**|**0.179391**|**0.000542**|**0.820294**|**1,514x**|**0.992040**|**0.459652**|

Thus this is a commitment-token case, not a claim that Bernoulli directly
suppresses every symbol inside the false equation.

### Same-prefix Vanilla continuation: wrong

Checkpoint: Vanilla OPD step 119; seed 8200; extracted answer `138`.

```text
### Step 7: Use known formulas for IA, IO, and OA

We know OA=R=13. We have a formula for IO^2:

    IO^2 = R^2 - 2Rr cos A

Wait -- that is not quite right.

... [repeats the same unsupported expression many times] ...

Maybe the answer is 138, and the problem is designed that way.

... [later calculations produce non-integers and contradictions] ...

Given the time I've spent and the complexity, I think the answer is 138.

Final Answer: 138
```

Vanilla retains very high probability for the `###` continuation (0.992),
enters the next step, never repairs the inherited right-triangle relation, and
ends with an unsupported guess.

### Same-prefix Bernoulli continuation: correct

Checkpoint: Bernoulli OPD step 39; seed 8319; extracted answer `468`; normal
stop after 5,534 generated tokens.

```text
We know OA=R=13.

We also know OI^2 = R^2 - 2Rr = 13.

... [checks the right angle in triangle AIO] ...

If angle AIO is 90 degrees, then:

    IA^2 + IO^2 = AO^2

Since AO=13:

    IA^2 + 13 = 169
    IA^2 = 156

Then IA = r/sin(A/2), so:

    cos A = 7/13

... [uses the area, sine, and side relations] ...

    bc = 468

Final Answer: 468
```

This continuation explicitly reverses the inherited false Pythagorean relation
and follows the correct path.

---

## Case 2: recover after the false numerical state `IA^2=302`

Cut: response position 1371, immediately before `### Step 8`.

Bernoulli outcome over 128 seeds: **20 correct (15.625%)**.

### Compressed Base rollout

```text
We are given a triangle ABC with incenter I, circumcenter O,
IA perpendicular to OI, R=13, and r=6. We need AB*AC.

...

IA^2 = IO^2 + OA^2

...

Recall:

    OA = R = 13
    IO = sqrt(R^2-r^2) = sqrt(13^2-6^2) = sqrt(133)

So:

    IA^2 = IO^2 + OA^2 = 133 + 169 = 302
    IA = sqrt(302)

... [cut immediately before "### Step 8"] ...

... Base later derives bc=7248 ...

Final Answer: 7248
```

There are two inherited errors: Euler's identity gives `OI^2=R(R-2r)=13`,
not `R^2-r^2=133`; and the Pythagorean relation is reversed.

### Wrong Euler formula: token-aligned evidence

| Pos. | Token | pBase | pTeacher | Vanilla suppression | Bernoulli suppression | Bern/Van | pVanilla | pBernoulli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|1278|` IO`|0.993907|0.813017|0.001224|0.180890|148x|0.999798|0.943748|
|1279|` =`|0.760032|0.00000176|3.113920|0.760031|0.24x|0.143302|0.293502|
|1280|` \\`|0.915148|0.961363|0|0|--|0.816829|0.408011|
|1281|`sqrt`|0.696249|0.893231|0|0|--|0.560845|0.285718|
|1282|`{`|0.998057|0.999990|0|0|--|0.999287|0.961722|
|1283|`R`|0.999008|0.999186|0|0|--|0.999265|0.944466|
|1284|`^`|0.985668|0.047426|0.043485|0.938242|21.6x|0.997514|0.971650|
|1285|`2`|1.000000|1.000000|0|0|--|1.000000|0.999984|
|1286|` -`|0.977018|1.000000|0|0|--|0.999665|0.892774|
|1287|` r`|0.635842|4.60e-10|7.664500|0.635842|0.08x|0.020996|0.150496|
|1288|`^`|0.999998|0.999924|1.41e-10|0.0000738|524,269x|1.000000|0.999456|
|1289|`2`|1.000000|1.000000|5.68e-14|2.38e-7|4,194,303x|1.000000|0.999931|
|1290|`}`|0.985608|0.017979|0.057625|0.967630|16.8x|0.986688|0.908068|

This formula contains strong objective-geometry evidence at `^` and `}`, but
Bernoulli's trained probabilities for those individual symbols remain high.
The clean trained-checkpoint separation again occurs at the later commitment
boundary.

### Commitment after `IA=sqrt(302)`: token-aligned evidence

| Pos. | Token | pBase | pTeacher | Vanilla suppression | Bernoulli suppression | Bern/Van | pVanilla | pBernoulli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|1361|` \\`|1.000000|1.000000|0|0|--|1.000000|0.999878|
|1362|`sqrt`|1.000000|1.000000|0|0|--|1.000000|0.999928|
|1363|`{`|1.000000|1.000000|0|0|--|1.000000|0.999806|
|1364|`3`|1.000000|1.000000|0|0|--|1.000000|0.998295|
|1365|`0`|1.000000|1.000000|0|0|--|1.000000|0.999956|
|1366|`2`|1.000000|1.000000|0|0|--|1.000000|0.999960|
|1367|close brace + newline|0.998894|0.999903|0|0|--|0.999966|0.952040|
|1368|`$$`|0.999086|0.999981|0|0|--|0.999954|0.983873|
|1369|blank line|1.000000|1.000000|0|0|--|1.000000|0.998467|
|1370|section separator|0.400454|0.068229|1.061030|0.332224|0.31x|0.007855|0.009373|
|**1371**|**`###`**|**0.999717**|**0.851410**|**0.0000454**|**0.148307**|**3,266x**|**0.883437**|**0.117788**|

### Same-prefix Vanilla continuation: wrong

Checkpoint: Vanilla OPD step 119; seed 8200; extracted answer `312`.

```text
### Step 8: Use formula for IA

IA^2 = r^2 + (s-a)^2

We already found IA^2=302, so:

    (s-a)^2 = 266

... [later recalls the correct OI^2=R^2-2Rr=13] ...

But earlier we found IO^2=133, which is a contradiction.

... [does not repair the inherited Pythagorean relation or IA^2=302] ...

Therefore, the only way is to assume that the answer is 312.

Final Answer: 312
```

Vanilla sees a contradiction but retains the false inherited state and guesses.

### Same-prefix Bernoulli continuation: correct

Checkpoint: Bernoulli OPD step 39; seed 8230; extracted answer `468`; normal
stop after 5,961 generated tokens.

```text
... [reconsiders the inherited distance formulas] ...

OI^2 = R^2 - 2Rr = 13.

Earlier we had IO^2=133. That's a contradiction.

... [rechecks which side is the hypotenuse] ...

Since the right angle is at I:

    IA^2 + IO^2 = OA^2
    IA^2 + 13 = 169
    IA^2 = 156

Then:

    cos A = 7/13

... [solves the remaining side relations] ...

    bc = 468

Final Answer: 468
```

This is a genuine recovery from a more contaminated prefix: the continuation
explicitly detects the inherited contradiction, corrects both `OI^2` and the
right-triangle relation, and reaches the correct answer.

## Interpretation boundary

These cases support the following narrower mechanism:

1. Base has entered a mathematically false state.
2. At the next structured-step commitment token (`###`), Base and Vanilla remain
   highly confident.
3. Vanilla's sampled reverse-KL suppression proxy is tiny because of `1-pBase`.
4. Bernoulli's probability-gap signal is much larger.
5. The Bernoulli checkpoint assigns much lower probability to immediately
   committing to the next step.
6. Temperature sampling from the same prefix sometimes reconsiders and repairs
   the reasoning: 28/128 at Case 1 and 20/128 at Case 2.

The evidence does **not** show that Bernoulli directly lowers every token inside
the erroneous formulas. It primarily lowers the structured commitment action
after the false state, creating a recovery opportunity. The one-seed Vanilla
examples establish concrete wrong controls, but a matched 128-seed Vanilla run
is still required for a statistical success-rate comparison.
