# SPDX-License-Identifier: Apache-2.0
"""Function words, for highlighting only: late-interaction token vectors are contextual, so a
"the" aligns as strongly as a noun and the cosine cannot tell them apart. Matching them is not
what a reader wants marked. Lowercase; the library's main languages."""

STOP = frozenset(
    """
a an the and or but nor so yet if then than that this these those there here what which who whom whose
why how when where while of in on at to from by for with without within into onto upon about above
below over under between among through during before after since until as is are was were be been
being am do does did done have has had having not no yes it its it's he she they them their his her
him we us our you your i me my mine all any some each every both either neither one other such only
own same too very can could would should will shall may might must just also more most much many few
again further once out up down off whether because though although even ever never always often
let made make makes new good used use uses using way ways like
и в во не на я что тот быть с со а весь как она он оно они мы вы ты это по но к ко у же вот от из
за так о об для бы ли если уже или ни да нет его ее её их им ими ему ей нам вам мне меня тебя себя
был была было были будет есть этот эта эти этого этой этих того той тех там тут здесь где когда
почему зачем как какой какая какие который которая которые которого чтобы потому так также
только еще ещё уж даже лишь все всё всех всем при над под про через между без до после перед
der die das und oder aber nicht ein eine einer eines einem einen ist sind war waren zu im in am an
auf aus bei mit nach von vor für über unter durch als wie wenn dass daß es er sie wir ihr ich du
le la les un une des du de et ou mais ne pas est sont était dans sur sous pour par avec sans que qui
quoi dont où il elle ils elles nous vous je tu ce cette ces au aux
el los las y o pero no es son era en con por para sin que quien como cuando donde lo se su sus
et in est non ad cum de ex per pro sed ut ab quod qui quae quam sunt esse etiam atque neque nec
il lo gli e o ma è sono era nel nella con per tra fra che chi come quando dove
""".split()
)
