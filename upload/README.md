# Fieldroom • NFL simulation lab for mobile browsers

Deploy the contents of this folder to a private GitHub repository. In Streamlit Community Cloud, select the repository and app.py with Python 3.12. Keep access private. Start with 5,000 trials. Open the upper-left sidebar for games and pages. A new browser session can start with different settings.

## What is included

| Location | Contents |
|---|---|
| app.py, .streamlit | 15 dashboard views, dark theme, filters, exports and session controls |
| feeds.py | Downloads, validates and compacts data into season snapshots |
| features.py | Pregame roles, position logs, opponent adjustments, opportunity allocation |
| engine.py | Numba-compiled play and clock simulation, in batches of up to 5,000 games |
| boxscore.py | Per-period team stats, scorer summaries and joint trial selection |
| markets.py, review.py | Distributions, price analysis, correlations, exports and saved results |
| evaluate.py | Walk-forward replay, weight comparisons, calibration, stability and ROI |
| data/2026 | December 25 snapshot with 225 completed games and the 272-game regular-season schedule |
| reports/2026 | Packaged backtest, calibration, weight trials, stability and example CSVs |
| runs | Saved trial arrays for BUF at DEN and LA at SEA in Week 16 |
| templates | Header-only CSVs for user inputs |
| tests | Offline consistency, input isolation and dashboard tests |

## A useful first session

1. Select Week 16 and BUF at DEN, or choose any scheduled matchup. LA means the Rams. LAC means the Chargers. Custom matchups assume equal rest and a home venue. A team on bye may have only a provisional lineup from recent usage.
2. Visit **Injury Report**. Review injured players, reserve status and expected roles. Check Out to exclude a player or clear it to model a return. Mark one available QB per team as Starter only to change the default. Target and carry multipliers scale relative opportunities before shares are normalized. A multiplier of zero removes that type of opportunity. The table below the editor shows the resulting shares.
3. In **Model Settings**, choose any weather scenario and team pass-rate change in percentage points. Zero wind and no precipitation mean no weather adjustment. These are assumptions. The app does not retrieve a live forecast. Enter a different random seed for a fresh independent run. Repeating a run with the same seed and inputs reproduces the same sample on the same software stack.
4. **Game Simulator** defaults to 5,000 trials. Select 1,000, 5,000, 10,000, 25,000, 50,000 or 100,000. Enter a home-team handicap and total to compare outcomes. A negative handicap means the home team is favoured. The predicted score rounds each team mean. The seven-point interval with the highest frequency is shown alongside central ranges.
5. Save the full trial arrays at the bottom of the simulator. Load an included example by selecting its matchup, opening Save or restore and choosing its saved run. Saved trials retain their original seed, lineups and settings. The current historical panels can reflect a newer snapshot. Run game returns to current inputs.
6. **Weekly NFL Schedule** can replay completed games and simulate the slate with a different seed per matchup. Optionally save all of the trial arrays. **Raw Data** includes a trial matrix for the current run. CSV is lighter than Excel for large matrices.
7. **Player Projections** opens with Stat, Average, Line, Over and Under. When the line is a whole number, Push shows how often the result was exactly on the line. Change the stat and line above the table to update both views. Turn on **Show advanced stats** for the median, percentiles, standard deviation and exact counts. Projection exports use values from 0 to 100 in columns labelled with %. Other data exports retain their original units. **Alternate Lines** uses inclusive thresholds. **Touchdown Probabilities** distinguishes individual scorers from passing touchdowns.
8. In **Defence vs. Position**, rank by the selected metric, then check the sample size, season and short windows. On the team ranking pages, rates are per-game averages. The adjusted table shrinks outliers and accounts for opponent strength. **Correlation Simulator** evaluates two to eight events on the same rows, compares the joint rate with the product of individual rates and displays both event and raw correlations.
9. **Player Prop Analysis** accepts manual entries or an uploaded price file. **Backtesting** shows a packaged report immediately. New dashboard tests write to evaluations/<season> and leave the packaged report intact.

The server stores files locally and may reset them. Download important saved runs and reports. Scenario overrides and uploaded CSVs are session inputs. Refreshing sources starts a new snapshot and clears supplemental charting. Save important runs before refreshing. Prices never enter the football simulator.

## First-quarter stats and running back receptions

Choose **Player Projections → 1Q** to see the opening quarter for the selected player. Use **Past games and usage** for the game log, season, last five, last three and venue splits. **All players** compares the same threshold across both rosters. Filter by team, position or name. **RB receiving** compares the backs by average receptions, targets, receiving yards and the chance of 1+, 2+ or 3+ receptions. Turn on the extra columns for 4+, 5+ and a receiving touchdown. Click a column title to sort. Both periods include these views.

The period selection also applies to Defence vs. Position, Player Prop Analysis, Alternate Lines, Touchdown Probabilities and Correlation Simulator. **First TD** in 1Q requires a touchdown during that quarter. A scoreless quarter stays in the denominator. The first touchdown in the second quarter never counts as a 1Q hit. **Raw Data** includes trial-level 1Q results. **Backtesting** has a separate player period selector.

Every simulation records player totals after plays starting in the first 15 minutes, including the last play that crosses the quarter boundary. The next quarter continues from that possession and down. Estimates use the same player usage and efficiency model throughout the game. Opening-drive play scripts and player usage are not fitted separately. Treat 1Q results as estimates. The full-game price calibration screen is disabled for 1Q.

Historical 1Q logs use the quarter in the original play data. They exclude deleted plays and two-point attempts. A confirmed game appearance contributes a zero when the player had no touches in that quarter. That does not establish whether the player was on the field during 1Q. A missing game log is excluded. When a weekly feed lists a two-way player at a defensive position, a matching offensive snap record can establish the skill position for that game.

## Projected Box Score

Choose the view directly below Game Simulator. The page uses the same simulation, lineup and injury settings as the rest of the dashboard. Choose Full game or 1Q. Download the complete Excel workbook at the bottom or export a single table. All percentages in these exports use 0 to 100.

- **Mean Game** averages every outcome including zeroes. **Median Game** takes the middle value of each stat independently. The total uses the distribution of combined points. Individual medians need not add up to the team median. Both views show unconditional touchdown chances across all trials, including those with no TD. The TDs column shows the selected average or median.
- **Representative Game** selects one trial with the smallest sum of squared standardized differences from each team's average points, plays, turnovers, gross passing yards and rushing yards. Ties use the first trial. A representative team result can still feature unusual individual performances. Changing the period selects a new representative for that period.
- **Random Game** selects one trial uniformly on first opening. Draw another game changes the trial without rerunning the model. Switching periods keeps the same trial number. A new simulation can change what happened in that trial.
- In single games, the scorers table lists everyone credited with a touchdown and separates runs, catches and defensive scores. Passing TDs are shown under Passing. The engine records defensive TDs by team. If both defences score and a defence scored first, the first defensive team is unknown. The model has no special teams return TDs. A scoreless first quarter has no first TD scorer.
- Team net yards subtract sack losses. Player scrimmage yards are rushing plus receiving. In a single trial, rows without activity are omitted from rushing, receiving and scrimmage tables.

## Custom lines

A blank field uses the default threshold shown in the box. Type a line and press Enter. Click **Default** or delete the number and press Enter to restore the original comparison. Zero is a valid custom line. Switching player, stat, period or matchup clears the previous custom line. Each correlation leg has its own reset. The all-player view keeps a shared line while you filter the table.

Sportsbook fields start empty. **Add to comparison** stores the entry and clears the inputs. **Clear inputs** leaves the earlier comparisons in place. When importing a sportsbook CSV, include only lines for the currently selected period. Price comparisons for 1Q and the full game are stored separately.

## Saved simulations

Game Simulator lets you download a saved run for the Windows edition. Place its .npz file in the Windows runs folder and open the corresponding matchup. Phone and PC installations do not sync. Saved files on the server can be read by people with app access. Keep this deployment personal.

## Comparing everyone in the game

Select **Player Projections → All players** or **Touchdown Probabilities**. Both start on **First TD**, highest chance first, with both teams included. Choose a team, select one or more positions, or type a name. Game rank always refers to the full eligible group. Tied counts share a rank. Filters change only the rows shown, so a player’s chance is always measured against all simulated games. Defensive first touchdowns and games without a touchdown leave no offensive first scorer.

Use **Rank by** to switch to anytime TD, multiple scores or a scoring type. All players also supports a common stat line and Over, Under or At least. **Show fair odds** converts the model rate excluding pushes to an American price. These are model estimates. No live sportsbook feed is used. Exports include the filtered rankings, selected event, matchup and simulation count.

## Data coverage and cutoffs

The packaged snapshot was built at 2026-12-25 18:36:49 UTC, 1:36 p.m. Eastern. The completed sample ends with Houston at Philadelphia in Week 16. Week 16 projections use team and player performance through Week 15. The roster, injuries and depth feeds have different publication times from advanced pressure and missed-tackle data. Inspect **Raw Data** for feed coverage and source URLs. A blank is unavailable or inapplicable. Presence on a depth chart does not confirm active status.

- Game logs require a final score, play-by-play end marker and weekly player file. All features use **weeks before the selected week**. This conservative cutoff ignores games earlier in the same week. It avoids cross-game leakage and also prevents a Week 1 projection in a fresh season.
- Depth charts use the latest team snapshot timestamp strictly before kickoff. Historical replays exclude the untimestamped weekly injury report, current roster codes, final weather, game result, market line and recorded starting QB. Public game logs can include later statistical corrections. This is a retrospective replay, without an exact archive of every publication as it stood on game day.
- For future scheduled games, explicit Out reports and roster codes RES, INA, DEV, EXE or CUT are excluded. Questionable and doubtful players remain available by default. Check late changes manually. Line and defensive injuries show in the report but do not automatically translate to player-specific efficiency penalties. A team pass-rate override can approximate a scheme change.
- Automatic refresh checks on launch and interaction once the snapshot is six hours old, with a 30-minute retry interval after a failure. Manual refresh bypasses the timer. Missing core data leaves the last snapshot in place. Optional feeds can be missing in a new snapshot and are flagged. The dashboard does not run a background job after it closes.
- To transition to 2027, change Season and refresh once the first completed week and its player feed are posted. The new season has its own folder. Use Week 2 onward. No 2026 games silently fill missing 2027 data. Check for any upstream schema changes or new team codes. The packaged 2026 benchmarks do not transfer to another year.

## How the estimates are built

**Team strength.** The requested starting weights are 45% season, 25% recent, 20% matchup and 10% situation. The team model starts from the observed league rate. It adds a shrunken season deviation, a centred last-five deviation and a shrunken opponent allowance deviation. The situational weight scales home field, rest and weather adjustments. The user-adjusted weights normalize to sum to one. The last three are a diagnostic window. The last five contribute the change from the season rate, so they are not added again at their full level. The recent and season estimates are still statistically related.

On a game log, 65% of the previous opponents’ excess performance is removed using their other eligible games with shrinkage. The model then adds four league-average games to team rates. Pass tendency blends neutral and overall dropback rates. Neutral means a margin of seven or less in the first three quarters, outside the last two minutes of a half. Success means positive EPA. Explosive means a rush of at least 10 yards or a pass of at least 20 yards. The red-zone rate uses touchdown drives among drives with an offensive snap inside or at the 20. Pressure and hit rates are indicators of protection, not blocking grades. TOP sums possession times on drives represented by offensive snaps.

**Position and player data.** Roles use chart order plus strictly earlier usage over the latest five chart weeks, including target or carry share, snap rate and route participation when available. Fullbacks enter the RB pool. There is one simulated starting passer per team. All competing receiving and rushing shares sum to one in their own pools. The active order changes when players are removed. Small samples shrink to position priors. Red-zone usage incorporates goal-line carries and end-zone targets. Separate target and rushing multipliers allow what-if scenarios.

QB passing and rushing logs aggregate the position. Numbered skill positions are chart and usage estimates. A role missing its matched appearance is excluded, which can bias sparse samples. Rates use the observed appearances in the selected number of team games. YPR and YPC use aggregate denominators. Rankings ascend, with ties sharing the lowest applicable rank. The percentage comparison uses the mean of reporting defences. Where available, role-specific targets, carries and yards per touch move allocation and efficiency. The home/away, similar-defence and game-state splits are diagnostics and do not each enter as separate overlapping weights. Coaching is reflected in observed tendencies and a manual pass-rate adjustment.

**Simulation.** Each game starts at a randomized field position. The engine tracks halves, down, yards to go, field position, actual possession, margin, time and overtime. Plays compete for clock and touches. Rush and completed-pass yardage are drawn from 1,000 quantile points of earlier same-season plays split by short yardage. Opponent, team, weather, player ability and game-level shocks modify outcomes. End-zone boundaries cap gains. Late leaders can kneel, trailing teams throw more, and fourth downs can trigger attempts, field goals or punts. Each completion credits both passer and receiver. Sacks reduce team net passing yardage. Defensive turnover returns can score. Regular-season overtime has a ten-minute limit and an opportunity for both sides subject to the clock. Postseason overtime continues to a winner.

This is an approximate football model. Some coefficients, goal-line choices, clock runoff, penalties, returns, field goals and extra points are heuristics. There is no explicit timeout inventory, full special-teams return model, individual defensive assignment, in-game injury process, backup substitution or play-level weather forecast. The first-TD market can remain unassigned after a defensive TD or a scoreless TD game. The player scoring model covers offensive rushing and receiving touchdowns only. Check any book-specific settlement rules. Distributions represent game randomness under the selected assumptions. They omit the full uncertainty in estimated model parameters.

## Optional inputs

Use the header-only CSV templates. Team codes and player IDs come from **Raw Data** and the player lookup in the prop view. Use decimal points, not percent strings.

| Template | Required conventions |
|---|---|
| offers.csv | One row per offer. Use team, player_id, stat, side, line, odds and optional opposite price. Use American prices with magnitude at least 100. |
| history.csv | Add game_id, captured_utc in ISO 8601 with time zone, source and verified set to true only after independent verification. One row represents one historical unit. |
| alignment.csv | One row per completed game, offensive team and player ID. Use Slot or Outside for predominant WR alignment, and route counts when known. A blank field stays unknown. |
| coverage.csv | One row per game and opponent, where opponent is the defending team. Man and zone shares range from 0 to 1 and are descriptive. |

Supported side values are over, under and at_least. Over and under are strict, with equality refunded. At_least includes equality. Stat keys appear in the exported player table. A first touchdown is represented by first_td with a threshold of one for at_least. Opposite prices must refer to the matching complementary side under the same rules. No prices are bundled as example prop offers.

Implied probability equals one divided by decimal odds. Two-sided no-vig probability divides the chosen implied probability by the sum for both sides. Fair odds and edge condition on non-push trials. Edge uses no-vig when provided, otherwise quoted break-even probability. EV per unit equals hit probability times decimal odds plus push probability minus one. The historical hit rate counts observed appearances with the selected team. The correlation tool counts a push as a missed event and does not attempt book-specific parlay settlement.

The uncertainty screen uses the packaged, earlier-week evaluation at the same position, statistic and fixed reference line. It needs at least 80 estimates within 7.5 percentage points. It blends observed frequency with 25 model-weighted observations, subtracts an approximate 1.96-standard-error allowance including simulation error, then another 2.5 percentage points. A review flag requires this lower screen to exceed the quoted break-even rate and positive model EV. This heuristic is not a formal interval for correlated samples. Other lines, changed weights, saved runs and custom scenarios can remain unvalidated. No positive result is guaranteed. For historical ROI, the application requires user-attested verified prices before kickoff. It cannot authenticate the external source. It reports the average flat-unit result across all matched imported rows, without retrospective selection by outcome.

## What the 2026 replay showed

The packaged replay used 5,000 games per matchup and weight set. It includes 209 games from Week 2 through the first completed Week 16 game. Two ties are omitted from winner accuracy. The forecast for scoring a home win uses the win rate plus half the tie rate for Brier scoring. Winner picks use the sign of expected margin. Schedule lines are benchmarks only and lack verified capture times.

| Measure | Model | Prior season-to-date averages | Schedule market |
|---|---:|---:|---:|
| Correct winners | 133 / 207 | 125 / 207 | 138 / 207 |
| Winner accuracy | 64.3% | 60.4% | 66.7% |
| Margin MAE | 9.75 | 10.89 | 9.16 |
| Margin RMSE | 12.57 | 14.18 | 11.76 |
| Total MAE | 11.28 | 12.02 | 10.27 |
| Team score MAE | 7.63 | 8.34 | — |

Home-result Brier was 0.225. The 45/25/20/10 weights minimized training Brier among four candidates in Weeks 2–9, covering 120 games. They remained the default. Weeks 10–16 supplied 89 evaluation games, with 61 correct picks in 88 decisions and Brier 0.212. A different mix led on the later games by a small amount. That evaluation was withheld from the weight selection step. General engine choices were informed by observed season totals, so a truly prospective accuracy claim would require future untouched games.

There were 5,224 matched player-games and 1,979 projected entries without a matched appearance. Players absent from the projected pool do not enter the matched errors either. Historical availability is a significant source of selection bias. On the matched sample, WR receiving yards averaged 5.35 yards below results, RB rushing yards 3.13 below, TE receiving yards 1.47 below and QB passing yards 2.69 above. The player_metrics.csv report includes comparable baseline sample sizes. There is no verified historical ROI or demonstrated profitable betting edge.

The 1Q replay includes 1,336 matched running back appearances. Reception forecasts averaged 0.043 catches below the recorded first-quarter totals. Among 1,274 appearances with a prior history, the average absolute errors were 0.374 catches for the simulation and 0.374 for the player's previous 1Q average, rounded to three decimals. This comparison provides little evidence of an improvement over a simple baseline. See q1_player_metrics.csv for the other first-quarter results.

The stability study used six seeds per matchup for BUF–DEN, LA–SEA and SF–KC. Each seed uses nested prefixes of a 50,000-game run. Values below average the within-matchup standard deviations. They measure sampling noise only.

| Simulations | Home win, percentage points | Total points | Away QB yards |
|---:|---:|---:|---:|
| 5,000 | 0.48 | 0.162 | 0.94 |
| 10,000 | 0.36 | 0.129 | 0.56 |
| 25,000 | 0.23 | 0.091 | 0.37 |
| 50,000 | 0.22 | 0.072 | 0.37 |

5,000 is reasonable for exploration. More trials reduce sampling variation. They cannot correct systematic bias or missing availability.

## Running from a terminal

From the project directory in PowerShell, the following commands install and start the app without changing execution policy.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For development, use the same interpreter to install pytest and run `python -m pytest -q`. To download a season run `python feeds.py 2026`. To rerun the default four-way comparison run `python evaluate.py 2026`. The command-line evaluation **replaces** reports for that season. The in-app evaluation uses a separate folder. The example script recreates two Week 16 runs using the current snapshot. Availability can change after kickoff.

