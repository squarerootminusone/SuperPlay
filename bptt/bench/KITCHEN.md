# Squeezing the three objects on a kitchen scale

This test needs no robot hand. It measures how hard each object pushes back as it is squashed, how much of that comes back on release (the loop), and the dent left afterwards (set). `bench/reference.py --squeeze` merges your numbers into the reference bench, and `tools/benchmatch.py` fits the objects' springs to them.

You need:
- a kitchen scale reading to 1 g;
- a ruler;
- about 20 plastic cards (bank, loyalty or ID cards). A card is 0.76 mm thick (ISO 7810), so a stack of 2 is 1.5 mm and a stack of 4 is 3 mm;
- two equal stacks of books a little taller than the scale with the object on it;
- a stiff board, such as a cutting board, long enough to bridge the two stacks;
- about 4 kg of books or bottles to put on the board.

## The setup: a bridge you lower card by card

Put the scale between the two book stacks, with the object on the scale. Lay the board across the stacks so it passes just over the object. Then put a pile of cards under the board's ends, on top of each stack, until the board just touches the object and the scale reads 2 to 5 g. That is zero. Load the board with the 4 kg so it sits firmly on the card piles.

Take two cards from under **each** end of the board, so it drops 1.5 mm. Wait 2 s, then write down the scale reading. Keep going in 1.5 mm steps, then put the cards back two at a time and read on the way up. The scale reads only the force on the object, because the board's own weight rests on the stacks.

## Each object

1. **Weigh it first** (grams).
2. **Toilet roll:** lay it on its side, so the board squashes it across. Go down to 12 mm: 8 steps of 2 cards.
3. **Stress ball:** go down to 10 mm. Steps of 1.5 mm are fine, so the last step is 10.5 mm.
4. **Spatula:** hold the handle flat on a book stack with a heavy book on it, and let the rubber end stick out past the edge. Put the scale under the rubber end, 1 cm from its tip, on a pile of cards. Start where the tip just touches the scale. Then add cards *under the scale* to push the tip up, 2 cards at a time, to 15 mm, and take them out again. Write down the free length of the rubber end, from the handle to the tip.
5. **Set:** after each object comes back up, lift the board away. Ten seconds later, add cards until the board touches the object again (2 to 5 g on the scale). The cards you did **not** need to add, compared with the start, are the set. Write it in cards.
6. **The fast squeeze:** set the card piles at the full depth, with the board lifted off the stacks by hand. Push the board down onto the stacks in about a second, and hold it there. Film the scale and note the reading 1 s and 5 s after it lands. Then lift the board off and measure the set as in step 5.

Also measure:
- the roll's outer diameter, length and inner tube diameter;
- the ball's diameter;
- the spatula's handle length, the rubber end's length, width and thickness, and what the handle is made of.

## What to send back

Paste it in any form. A table like this works:

```
tproll   mass 118 g   outer 110 mm, length 100 mm, tube 42 mm
slow  down: 0mm 3g, 1.5mm 40g, 3mm 85g, ...   up: 12mm 610g, 10.5mm 480g, ...   set 1 card
fast  1s: 650g  5s: 600g  set 2 cards
```

The scale's grams are converted to newtons (× 0.00981), and the card counts to millimetres.
