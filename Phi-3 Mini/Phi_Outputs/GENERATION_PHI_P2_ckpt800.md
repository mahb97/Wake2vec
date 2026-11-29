# Phi-3.5-mini-instruct P2: generation samples at `checkpoint-800`

Nine samples generated 28 November 2026 from the step-800 LoRA adapter, the checkpoint that minimises held-out loss for this phase.

Analysis of these samples is in `ANALYSIS_PHI_P2.md`. This document is the record of what was produced, unedited.

## Conditions

| | |
|---|---|
| Model | `microsoft/Phi-3.5-mini-instruct`, native `Phi3ForCausalLM`, 4-bit NF4 |
| Adapter | `full_checkpoints/step_0800`, LoRA r = 8, alpha = 16 |
| Verification | active adapter `ckpt800`, `lora_B` norm 4.778390, embedding Frobenius 404.0867 unchanged, `global_step 800` |
| Prompt | `riverrun, past Eve and Adam's,` |
| Decoding | `top_p` 0.92, `top_k` 50, `repetition_penalty` 1.15 |
| Max new tokens | 300 |

The prompt is the opening of *Finnegans Wake*. It is excluded from every figure below; only the continuation is counted.

Samples are reproduced exactly as emitted, including whitespace runs and punctuation sequences, which are part of the result. Em dashes inside the samples are the model's own output, Joyce's dialogue marker, and are not editorial.

## Summary

| # | temp | tokens | lexicon share | coinage types | type/token | top-10 share | shared 3-grams |
|---|------|--------|---------------|---------------|------------|--------------|----------------|
| 1 | 0.9 | 259 | 6.95% | 13 | 0.351 | 54.8% | 16 |
| 2 | 0.5 | 154 | 3.90% | 5 | 0.318 | 68.8% | 6 |
| 3 | 0.7 | 215 | 9.30% | 16 | 0.372 | 56.7% | 6 |
| 4 | 0.9 | 259 | 6.56% | 13 | 0.390 | 48.3% | 10 |
| 5 | 1.0 | 276 | 8.70% | 16 | 0.391 | 52.5% | 4 |
| 6 | 1.2 | 302 | 13.91% | 31 | 0.434 | 49.0% | 8 |
| 7 | 1.1 | 299 | 13.71% | 30 | 0.425 | 45.2% | 5 |
| 8 | 1.1 | 301 | 11.96% | 26 | 0.392 | 47.8% | 6 |
| 9 | 1.1 | 284 | 15.85% | 34 | 0.444 | 45.4% | 14 |

Total 2,349 word tokens. No 4-gram anywhere in these samples appears in `FW_TEXT.txt`; the longest shared span across the whole battery is three words, and every instance is a function-word sequence.


---

## Sample 1: temperature 0.9

*Run 1, single generation. 259 word tokens, 6.95% from the injected lexicon, 13 distinct coinage types.*

Coinages present: `bett`, `christianismus`, `coits`, `comest`, `countrary`, `diodying`, `emmets`, `gonn`, `hea`, `mayom`, `ofe`, `pinchapoppapoff`, `wher`

```
to

 it me, you the.

 the! of, all her of of to' and ise,
 in my a? at
 and and I, the orh aed as! of a

 by wher! on, the in,


 me of the ( and hea in,

and him of she the, to
da for a is

 and a'
 the the,, but his, to aon
t his

—'s the be be at. with a his., in on the, his the you you writ you

 all the
k' from the's

 diodying. was,
 I as all               ',
and.,
 Register in.

 to him,a is's to! you., in And' their?! her of
  comest of, he by, in!).

— and of. for.

thee, of
 the the
 countrary and of a, strang's your the

 all?, that to to of in the, S of his her of,

— his, I
.!,
—,!
 a'
 and for
 a ar..
 by she the, he of his was fory's' coits, you,,'s a. we's he in I, or you are

and be,. him ofe, alll of that in that of!;th's the and his of the, a, chary the!. you
                all of avo his not a for ( thew of,'s
 varios-'s of emmets and,'s of. to be,

 be', a, you of
 it to?, of
, and you andM the

 in's
! out for!
nem he nought,
the of
 the which.
, ofal, ninwith and]

 hes of you                 and
 all,

— it And to be chee with.

 the,
 Andof of at sure,
 they,

—.is the your and, to,? was the and his bett you his mayom.

era a,.

— christianismus! you
 a a,
 gonn coppersmith,! pinchapoppapoff
```


---

## Sample 2: temperature 0.5

*Run 2, temperature sweep. 154 word tokens, 3.90% from the injected lexicon, 5 distinct coinage types.*

Coinages present: `confesh`, `ferax`, `stil`, `thes`, `yous`

```
of
s
. of

 me the a'

and!.,, the, be in
 of his was for yous with a to, of it,
                the, the
, he ind the theh.

 of
 the my and

— of the and in,
r you of
 on is,
                to

and a.

a ('.

—..

—.

—.

—.


..

—,.

 all
t and.

.,.

—'

—? the thaty

—,

e.

's.

 by the the!

— it

 I,

—!

—.


 confesh!

—. his. the's


 by'



! to the

—'ss

—,
 and thes a

 all
 ferax the the the the the

's

 And,

 man

 the the


 the, as all

— or


's,, her of from in

—

'ed of
, it
s of
 for


! the the


 in


.,

the in.

—ms, poi
. I
 all and of


 all
— of the

—,

' the.

—

! the
s

 all

's and of the
! the (

— it the
 the the the

 of
—,
s,, his. his, the

's
 all the of stil.

' the
 his. the

 I.,

—,

—,


 is's his
 but his.

 of the

— I

 and the

 a I. the
 the
 a

— it

— it
```


---

## Sample 3: temperature 0.7

*Run 2, temperature sweep. 215 word tokens, 9.30% from the injected lexicon, 16 distinct coinage types.*

Coinages present: `anded`, `befor`, `buntingcap`, `chimmuck`, `cocottch`, `confesh`, `dimpler`, `garzelle`, `hea`, `litt`, `mirra`, `ofe`, `scurves`, `showerly`, `stil`, `thes`

```
., the of, to
 a,!,. me to you, of to a of, her of's
 Iand for the,
 his of anded of with the hea
 sheh I (

 he and's
on a at' a
 my'
's
— and a you of it.a.s
 it to., and ofe in
h.t. you
the, all
                                                                 cocottch

.. we?!

—. of their
,k the the
 a..

's And...!

—'s
 honest's.h
 be his of the a
               .

 is, to.. and.

s on. the to

 him in in the.

's.,. was by you
 to,
f dimpler to
 all the..! of.

—' the a of
is in
                                   , to

— garzelle...... that. to
 the my, befor confesh to of of a

 in. to..

's
                the. it.,. fou,,
 showerly


' like.
 chimmuck,, as, in for! mirra the the, stil to buntingcap of a' for..

 aing of. and..

 the in.
 all and, and,
 was to of at or
' the.

 and's,.,. thele.,
 a ( and's and, thes,.

's with, the the, of,
ay avo.'., the, the, the and
 a,
 in it. his. is. chee

— it.. to the
. and.

—'s,

 your'
!pandas her. from the
 of orangemanicing thee of,
the, for
 child a
d,
 a thos,ys,s
,'s to.,
 scurves, I my asthe,
—.

, it, of, the,
                                , in and to,,
! varios,
 his ins litt in. the rapidly., by the hea
 the
```


---

## Sample 4: temperature 0.9

*Run 2, temperature sweep. 259 word tokens, 6.56% from the injected lexicon, 13 distinct coinage types.*

Coinages present: `acity`, `befor`, `emmets`, `everyelsesbody`, `gageure`, `hea`, `hig`, `hunfree`, `oudchd`, `patrecknocksters`, `scaper`, `sor`, `wher`

```
of
, to the a! was. his as                 I
,a to to,
 in 's. me
s his to for in with to.,w—! your to
 and'sand.. ( the,'
 is their.


! it
 is and wase' that's all the.
in a. with you, toy I
. was a and of
f I's of was the..
                me sor And is and and
d he
 with of out, up. on in. you to ( theh with,
and ofthe be
! emmets, I, the
 fou'. hea,,
 and! the and the
 they of, onthe; as
 one it is the and all in your in- you in a
e. iner.!.
 to. a? to?.

and.! the!.
. her is
 I. to
 shouloured their a from hea at.

 of he quickly my a he
 hig!. on. to in Born befor and I the and a by was of the               .. wher. but'
 it
 was him. heTri is his of.

— is to of.

 the and I for all his
r. all
.

o inisk
! say, you for of
. espellorh the's.. tothe ( and,
                 to like for
ARD they
 in the's or' from inamin,, for
 his,. and
the heutigen and to as all
 ( in a on. to Press
 one Jones ae hethe'
the if' oudchd! by it

and at. the And of
the I, theme and for vill. latitudinous the
 Pattern his's not, flitch in

.'s't of
 scaper is and,
 patrecknocksters
th I the
 at to'
s' everyelsesbody in thethe
                                }(\
f as?.

— And, and,'s
 you I, he' gageure.

—.
's she, of theed hunfree a his, his! of the

—,
 their me.. In' his,
acity of by.l you
```


---

## Sample 5: temperature 1.0

*Run 2, temperature sweep. 276 word tokens, 8.70% from the injected lexicon, 16 distinct coinage types.*

Coinages present: `amoist`, `anding`, `befor`, `blasses`, `cherubs`, `dogril`, `evabusies`, `for's`, `fors`, `hea`, `plundered`, `somekid`, `swee`, `wher`, `whoewaxed`, `yoush`

```
his, of
 the. as!
.ed' to' me
 for was. ( hea I and, the
' ofd be
 my' his we, of to is and- he a I! you And to shap
, ( a from,, in, my the  their myw. fou him I to.

the wast at'                ing,
and.. with..fe a the
 in her! of that
's
. her his.

! of,,
                to. on, all is? as of
 of— to. to for!
 was by his of amoist with a'olta

' their
 litt't

 in's as to.s in of the, for in you., the
, to the' for's and. his
on'ss of the andh in's
t's and
 wasaloneTri, is the
.
's and. ( and theFILESe' all, to his
 hisof he he by.t
r a the the from of it of to troth!
theor it. in the a' are and a to, and _ on she I her
                 evabusies the neap's in the for of
 spurt of occas in, I the, of
 in in and a within's I refleshmeant'ss assumthe your circumfluent of whoewaxed and and with
 numfitwraph
 T, in. in I and you. blasses and! was,!, his

 caledosian's (
 scurveski or with
 somekid. his of,? not yoush, thethe of in tickey, the                 of and
                runds and a in the the двух beforh and swee.a and h and,, for theirs the
 with!al which was wasle'fand. befor in the in the
 fors or. was the
the the hea like to in, for in
 up his yields of the in to anding on,.,

                                 dogril the ( the to
to the, to for in ins, all to to cherubs andlt. by? me a' of
 fablings's
,—h wher, in plundered, for
 kne's all avo his asuate, hip's of wheywhinginglyly
```


---

## Sample 6: temperature 1.2

*Run 2, temperature sweep. 302 word tokens, 13.91% from the injected lexicon, 31 distinct coinage types.*

Coinages present: `all's`, `amoist`, `askapot`, `aske`, `befor`, `berial`, `bladdy`, `carnons`, `chollar`, `confesh`, `covets`, `cru`, `diodying`, `dormont`, `for's`, `frome`, `fullstoppers`, `hea`, `hig`, `lonly`, `pinnance`, `placelike`, `rimrim`, `shoul`, `stripny`, `supercrowd`, `toun`, `wher`, `winker's`, `woful`, `zimmerminnes`

```
and, for
 in? or
w youd she the as to the of hisa,,er to and was all be    my. and                 to to the! he on, that
y!,ed
 the— mea of wher. to or a
s,. Ie a on,, you, withae a in ee
e''s. hea to! to of shoul. of of thea andthe
—.
s we of and covets lonly-tk their not by is! his you his he ins. you to one and' carnons to the her at' the. befor confesh it oft (h I. (. to his his, of
 and the fou of! aske it and'
 shap and to the a of
 bee the like' of,
                                                                 diodying of of of,
bur togethering's zimmerminnes
andofy for to
 your, his was
 colonial's of
 berial. And the hisd of
 the his the tos to in with in.

 the winker's The supercrowd
' as of the in a,e duggiess
 toed to, all on (!
 orangeman of, your the pinnance toun that
 andar he,. up, Wa of from and actress the. with
                 he his
the hig all's dormont a the of and chollar. his of. the you him by. of sehr.
. he frome he and of youthe that of frostwork his the..t
! amoist and generations.!. of trumpery andques was. of was ( that'sreducible ofly And. of that. for. askapot he to to woful to.
 his
                stripny,e but
 to ande And! her in,
                in it ofl yeux fromt of the
 of the you.w               ?zburg
ad of of thein.. for's
                                                ing
MIT's And, he, and's his for cru was of for her with bladdy was of, a
and it in. like And her! her
creens? of's. of for
t vincentian. in'alles!, for his. I. in for Head them, to and and fullstoppers if!t
 for's And rimrim
 in and wherd he, I wher placelike of
```


---

## Sample 7: temperature 1.1

*Run 3, sample 1 of 3. 299 word tokens, 13.71% from the injected lexicon, 30 distinct coinage types.*

Coinages present: `accourdant`, `alitten's`, `aske`, `bard's`, `befor`, `bett`, `blasses`, `bulbubly`, `busspleaches`, `capecloaked`, `everybothy's`, `furnitures`, `gnwrng`, `hea`, `hig`, `infinities`, `kissmans`, `meas`, `noveletta`, `porterpease`, `shoul`, `significat`, `soundhearing`, `stil`, `streetdoor`, `thes`, `virgilances`, `voluant`, `whoewaxed`, `winker's`

```
it
 to! of's, the
 in to a hea with,!s I I.' on,! of
 by on me as? and,
and he was of bes, of and to, he is as and?.
 or
 I mya he. And
 all her me and
 wherthe!t,
 a in for
 to fou
 the, mana., but. his that..
 me the thee (, And
 a,'' and. all oney'. the.s!.h the

— the and
-h.                on at!
ed a tickey I
 all! as, to all the
 with you to and shoul his significat. befor a with
 by the's theh with mondiale of meas He her
' prue, the hig their a, she blasses,
?; fromes all, in,
                                                 coppersmith
' C. to the. a the. her?s in.t,'s of- a header of
               , and of
 shap be to and. I is who the:Tri gnwrng and was
 whoewaxed, furnitures, the ofw and his the _ bard's aske. their in
                 your he on to the for be a and
 his wasa the— is in hosed theon of and heera? flannels Born. iter be the scald they to the thes of, he,
  I azs a the maggyn winker's,,'s of. to stil heutigen his and heat's
 Tof,
 it the head sp streetdoor the we but virgilances. the languages, So bulbubly
s to he of was
) kissmans to in the boland'srack, his from
 alitten's for thesob of, the thight. the soundhearing

and the! S in's the of!) for
 accourdant, all voluant was porterpease with infinities
in in chee's intd!, for, I and

 theed and preced busspleaches,
f Jones in bett..
ly, ( a up
 everybothy's
 capecloaked,, a!g of likec
' it all in
— of or, in her,'s the varios' silvering bonafidet's
's a, noveletta I of a
s therell a of her her of of, America tor in or
```


---

## Sample 8: temperature 1.1

*Run 3, sample 2 of 3. 301 word tokens, 11.96% from the injected lexicon, 26 distinct coinage types.*

Coinages present: `askapot`, `befor`, `buntingcap`, `flamme`, `guilders`, `hea`, `humanae`, `hypothecated`, `inkeptive`, `kitteney`, `knowed`, `niggerd's`, `o'cronione`, `onboiassed`, `oneday`, `pouved`, `prin`, `savingsbook`, `scats`, `scurves`, `stil`, `strayed`, `suivied`, `thorstyites`, `virgilances`, `whiss`

```
of
, to (
 is the of in,
 to the with of was a his to the a on a
 you
a ofh to all be of to as was
?athe                 their of a isa and onand. be,, facessa the as' it a!! for at
h.! of
 me and., and' in from I
 in and the
 all. the and of ( in
 a
 iny!, he you with is of of me
                thebru in the in, in ofer scats. he to for on onw
; determle in of,
, And of
k in.t, as, and was it in, the your! a,
strip aed. that',?in
 it was' be I and.s I the!
 I—
s her ofs Byis and,'s whiss (,
 it me, my
                                                                    int of the with in to
 is, thorstyites he
 his or. to
.

all, thos and is. andh, Ied hea he,
 a and from. for!

 avo byl it
 him,.  of of befor the the,, of ant but are of the inalles the to And in, all to to
- in int of I in remus to and to of I========k of
 beflorel the knowed
 nast mitre bette their
r the humanae,s wast tilly his
 was
s a prin asket flamme the he-d me, she his
t all                 of whoewaxedt ('s is in the virgilances,
 suivied and of a And with inf and!', squealing stil him on for buntingcap
' we' his then he, their a! niggerd's
 you it,, the pouved.
 Pressedly onboiassed to, current,
 inkeptive to askapot the the strayed the we I on
 ont a the a a, to and and if hypothecated isera.

 yourt, savingsbook of of? is the
the
 a to hea oneday in a in's (
 that for
 scurvese. hea hea?, for' guilders
.
and, the her,'s by? the
 scurves lif's,
 o'cronione kitteney.

 with, hea former, with
```


---

## Sample 9: temperature 1.1

*Run 3, sample 3 of 3. 284 word tokens, 15.85% from the injected lexicon, 34 distinct coinage types.*

Coinages present: `alls`, `askapot`, `aske`, `astirrup`, `blessted`, `boland's`, `bordles`, `crickcrackcruck`, `deffwedoff`, `evabusies`, `fablings`, `flup`, `forthe`, `furnitures`, `hea`, `laffey`, `langua`, `litt`, `notpossible`, `ofe`, `patrecknocksters`, `scurves`, `solase`, `spudds`, `sterres`, `stil`, `stripny`, `surtrusty`, `thes`, `theys`, `voluant`, `wher`, `whoewaxed`, `wolfsbelly`

```
of the
 of you at it,
 it
 with I a hea it on
 in's ash? and by? And be on
 thea of from all a of his ofe,. was. to. for be-

 hisr. you thes a

—'
 my his,,e I
 isand we all he to, with to in
 avo the

 ( a the!
 man langua (.h her

               and (. boland's. was (, in,.

, a of the..

,—, they with I the ( that? not
 me you and to!' furnitures of

                their.'s' for he dominical in all was. to the and, and the dozed of to or fou is andis's all bye. for the.

and and the surtrusty stil the for

 I wase ande but and in like and and
uate her thepandas the
the,the and
 of.

                 evabusies notpossible.! is it to him at! of

 of., you               h
s ( she..! a crickcrackcruck in inin of,, theys of of thes!, the, a' fablings And
 highpriest'sall, and hea of, all the askapot. to by!

 ist deffwedoff as
asz of stripny in that on him
!l

                 flup litt. the, forthe alls. the? that, T she wher and aske of her fellah to, for denier? was onee in Story in the in the
 bordles ( all be the up! to your emolument,
 Islam
 blessted me jureens's are ( of herme, that Jones he is spudds is's all hisms the,
! astirrup to to strings a and of with as wolfsbelly.

—'. the's and
                d that ( solase get, acqu in. the Dean his's and xi a,
 patrecknocksters heliolatry. to.. him?,
               !)! hist,wer of, was the sterres a at
 whoewaxed the shetan.

 scurves it!'sl,,of of
th the is, voluant is a and all!, the
em the
 a of, the laffey of. the======== a
```
