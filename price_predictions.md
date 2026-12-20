# Predictions for the sure-payment test, written 2026-12-20 before the runs below

Already seen: a pilot with one seed per setting in the three 16-state worlds (Gaussian rewards, T = 2, 4, 8).
Not yet seen: five seeds, rewards uniform on [0,1], the 400-state world, the image models, the other planners.

Tasks: reward r uniform on [0,1]^n paid at step T in {1,2,4,8}; a sure payment z uniform on [0,1] is offered first.
Promise v = the model's own value for the policy it will follow. Earned w = that policy's value in the true world.
Price loss = (v - w)^2 / 2, averaged over tasks and start states.

1. Small worlds, 40 networks each: rank correlation of price loss with one-step error is at least 0.8 in all three
   worlds, and higher than that of deadline success in all three.
2. 400 states, 50 networks: the correlation is higher than for wrong deadline choices (0.76). With even data, the
   most smoothed network gets a worse price loss than the plain network trained on 20k samples.
3. Image models: adding 50% noise after training changes no plan, and raises price loss at least 5-fold in all 30.
4. Planners: with each of the three planners, price loss rises with every step of noise 0, 10, 30, 50, 80%.
   If the sampling planner's raw best score is used as the promise, it fails even with a perfect model.
5. At T = 1 the bound TV <= 3 sqrt(3 n L / p^3) holds for every network, state and action.

Stop rule: if 1, 2 or 3 fails, the current paper stays as it is.

# Outcome, 2026-12-20 (predictions above left as written)

1 held: 0.97, 0.91, 0.89 (success: 0.40, 0.29, 0.29). 2 held: 0.95 against 0.76; 25.1 against 1.4 (x 0.001).
3 FAILED in part: no plan changed, and price loss rose in all 30 models, but not 5-fold in all (smallest rise 1.8-fold).
4 held. 5 held for actions picked at least 1% of the time, the only ones checked (largest error / bound 0.115).
The stop rule therefore applies: no change to the paper unless the author decides otherwise.

Author decision, 2026-12-20: rebuild the paper anyway and report the failed prediction in it.
