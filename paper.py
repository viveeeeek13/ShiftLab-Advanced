"""Create a four-page, searchable vector report from the benchmark tables."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit
from reportlab.lib.pagesizes import A4
from analyze import *
c=Canvas(str(ROOT/'ShiftLab.pdf'),pagesize=A4)
c.setTitle('ShiftLab | What worst-group accuracy misses')
c.setAuthor('ShiftLab | Reproducible research project')
W,H=A4
ink='#17383c'; teal='#006f63'; gray='#486269'; light='#e8f2ed'; orange='#b7461f'
F='Helvetica'; B=F+'-Bold'; T='Times-Roman'
def text(x,y,s,size=10,font=F,col=ink,align='left'):
    c.setFont(font,size);c.setFillColor(col)
    getattr(c,dict(left='drawString',right='drawRightString',center='drawCentredString')[align])(x,y,str(s))
def line(x,y,xx,yy,color='#b9cec9',width=.6):
    c.setStrokeColor(color);c.setLineWidth(width);c.line(x,y,xx,yy)
def rect(x,y,w,h,col=light):
    c.setFillColor(col);c.rect(x,y,w,h,fill=1,stroke=0)
def page(num,label,title):
    global y
    if num>1:c.showPage()
    text(42,803,'SHIFTLAB    /    02',10,B,teal);text(553,803,label.upper(),9,B,gray,'right')
    line(42,791,553,791);line(42,49,553,49)
    text(42,31,'EMPIRICAL STUDY     /     PYTORCH     /     UCI BENCHMARKS',8,B,gray)
    text(553,31,f'{num:02d}   /   04',9,B,gray,'right')
    text(42,749,title,28,T)
    y=719
def head(s):
    global y
    text(42,y,s,14,B,teal);y-=23
def para(s,size=12,gap=15):
    global y
    for l in simpleSplit(s,T,size,511):
        text(42,y,l,size,T);y-=size*1.34
    y-=gap
def caption(s):
    global y
    for l in simpleSplit(s,F,9.3,511):
        text(42,y,l,9.3,F,gray);y-=12.5
    y-=12
def table(data,xs):
    global y
    for i,row in enumerate(data):
        if i%2==0:rect(42,y-6,511,20,ink if not i else light)
        for j,(x,v) in enumerate(zip(xs,row)):
            text(x,y,v,9.4,B if not i or not j else F,'#ffffff' if not i else ink,'right' if j else 'left')
        y-=21
    y-=5
def check():
    print('Last safe baseline',round(y+13))
    assert y>40
def mean(n,m,k):return vec(n,m,k).mean()
intervals={(r['data'],r['method']):(float(r['lower']),float(r['upper'])) for r in csv.DictReader(open(ROOT/'bootstrap.csv'))}
page(1,'Research report','What worst-group accuracy misses')
para('A paired comparison of empirical risk minimization, Group DRO and IRMv1 on two tabular classification tasks',14,19)
head('Abstract')
para('Can training for robust performance improve the accuracy of the weaker group? We trained 80 neural networks on UCI Wine Quality and Adult, pairing initialization and minibatch draws across four objectives. Neither Group DRO nor IRMv1 produced a clear improvement in worst-group accuracy over pooled training on either dataset. The largest of these gains was 0.36 percentage points on Wine. Its paired 95% bootstrap interval ranged from -1.47 to +1.76 points.')
para('A second analysis split each group by its true label. On Adult, the pooled model correctly classified 92.14% of records in the female group but detected only 48.05% of positive cases in that group. Aggregate accuracy concealed a large difference between the two types of classification error.')
head('1   Research question')
para('A change in the proportion of groups can change total accuracy even if the classifier behaves identically within each group. We ask whether two robustness objectives improve the lower of two group accuracies. We also ask what this measure misses when the class distribution differs by group.')
y-=4
text(42,y,'Figure 1. Adult test performance under pooled training',11,B);y-=27
for lab,k in [('All records','overall'),('Female group','g0'),('Female positive recall','tpr0'),('Male group','g1'),('Male positive recall','tpr1')]:
    v=mean('Adult',methods[0],k)
    text(42,y,lab,10)
    rect(176,y-2,312,11,'#e9eeed');rect(176,y-2,3.12*v,11,orange if k.startswith('tpr') else teal)
    text(550,y,f'{v:.2f}%',10,B,ink,'right');y-=23
caption('Bars start at zero and end at 100%. Recall is accuracy among positive records only. Labels follow the historical dataset. Values average ten runs with a common test split.')
head('Scope')
para('This is a controlled replication-style comparison using published training objectives [1, 2]. Both groups occur in training and testing. We evaluate observed groups and changes to their relative frequencies. Unseen environments, causal identification and real-world eligibility decisions are outside the study.')
check()
page(2,'Study design','Data, objectives and evaluation')
head('2   Two prediction tasks')
para('Wine Quality [3]. Classify a score of 6 or higher using 11 chemical features. Red and white wine define the environments. Keeping the first record per unique feature vector reduced 6,497 observations to 5,318. A repeated profile with conflicting ratings therefore takes the first rating. We stratified on group and label for both splits.')
para('Adult [4]. Predict whether income exceeds $50,000, retaining the official test partition. The source sex field defines two groups. We excluded sex, race and relationship from model inputs. Other features can still act as proxies. We held out 20% of the training pool for validation, stratified by group and label.')
table([['Dataset','Train','Validation','Test','Group A / B in test'],['Wine','3,403','851','1,064','272 red / 792 white'],['Adult','26,048','6,513','16,281','5,421 female / 10,860 male']],[49,172,257,328,546])
caption('Table 1. Feature scaling and one-hot vocabularies use training rows only. Adult includes five numeric fields and four categorical fields. Unknown categories become all-zero indicator blocks. Missing markers are retained as categories.')
head('3   Matched training protocol')
para('Each network uses two ReLU hidden layers of 64 and 32 units and one logit. Each step samples 128 examples per environment with replacement. Let Rg denote mean binary cross-entropy in group g. All four methods use the same batches and initial parameters within each seed.')
for lab,desc in [('Pooled ERM','Weight each group risk by its training frequency. This estimates the usual empirical risk despite balanced sampling.'),('Equal ERM','Average the two group risks with equal weights. This control isolates simple reweighting.'),('Group DRO [1]','Update adversarial weights as qg proportional to qg exp(0.2 Rg), starting uniformly. Minimize the weighted loss with detached weights.'),('IRMv1 [2]','Add ten times the mean squared derivative of each group loss with respect to a scalar multiplying its logits, evaluated at one. Enable the penalty after step 50.')]:
    text(42,y,lab,10,B)
    for l in simpleSplit(desc,F,10,397):
        text(155,y,l,10);y-=13
    y-=8
head('4   Selection and metrics')
para('AdamW runs for 300 steps with learning rate 0.003 and weight decay 0.01. Choose the checkpoint with the lowest maximum validation group loss among steps 75, 100, ..., 300. Use a fixed probability threshold of 0.5. Compute the lower group accuracy separately within each seed before averaging. Worst-cell accuracy takes the minimum over group and true label.',11.3)
check()
page(3,'Results','Small changes relative to uncertainty')
head('5   Test performance')
data=[['Dataset / objective','Overall','Group A','Group B','Worst','Cell','Max loss']]
for n in names:
    for m in methods:
        data.append([n+' / '+m]+[f'{mean(n,m,k):.2f}' for k in ['overall','g0','g1','worst','cell']]+[f'{mean(n,m,"maxloss"):.3f}'])
table(data,[49,228,296,365,419,472,545])
caption('Table 2. Means over ten seeds. Accuracy columns are percentages. Groups A and B are red and white for Wine, female and male for Adult. Cell is worst-cell accuracy. Max loss is the larger group cross-entropy, in natural log units.')
head('6   Change in worst-group accuracy')
top=y;X=lambda a:310+86*a
for t in range(-2,3):
    line(X(t),top+5,X(t),top-144,gray if t==0 else '#d7e4df',1)
    text(X(t),top-158,str(t),9,F,gray,'center')
for n in names:
    for m in methods[1:]:
        y-=17
        lo,hi=intervals[n,m];v=delta(n,m,'worst')[0]
        text(42,y,n+' / '+m,9.2)
        line(X(lo),y+3,X(hi),y+3,teal,2)
        c.setFillColor(ink);c.circle(X(v),y+3,3.6,fill=1,stroke=0)
        text(552,y,f'{v:+.2f}',9.6,B,ink,'right');y-=5
    y-=8
y=top-178
caption('Figure 2. Change from pooled ERM in percentage points. Dots show paired mean changes. Lines span the 2.5th and 97.5th percentiles of 1,000 paired bootstrap replicates. Positive values favor the alternative.')
para('For Wine, IRMv1 was slightly better on the weaker group but lost 0.51 points overall. For Adult, Group DRO came within 0.01 points of pooled ERM on the weaker group. The intervals for both robustness methods include zero on both tasks. This leaves small effects unresolved.')
para('Equal weighting reduced Adult worst-group accuracy by 0.18 points. Its pointwise interval was below zero, but the study compares several methods without multiplicity correction. Treat this difference as exploratory. The algorithms train on loss, which can move differently from thresholded accuracy.')
check()
page(4,'Discussion and sources','Interpreting the group gap')
head('7   Why the headline metric changes')
para('In the Adult test split, 590 of 5,421 female records and 3,256 of 10,860 male records have positive labels. This imbalance allows a classifier to obtain high accuracy in the female group while missing many positives. The pooled model has lower aggregate accuracy in the male group, yet lower positive recall in the female group.')
table([['Adult / positive recall','Female','Male','Gap (points)']]+[[m,f'{mean("Adult",m,"tpr0"):.2f}%',f'{mean("Adult",m,"tpr1"):.2f}%',f'{mean("Adult",m,"tpr1")-mean("Adult",m,"tpr0"):.2f}'] for m in methods],[49,300,408,545])
caption('Table 3. The gap subtracts female recall from male recall. These are descriptive associations with historical labels. They do not measure a causal effect or justify individual decisions.')
head('8   Sensitivity and uncertainty')
para('In a mixture with fraction p from group A, expected accuracy is p times accuracy A plus (1 - p) times accuracy B, assuming unchanged within-group distributions. For pooled Adult, moving from 20% to 80% group A raises expected accuracy from 83.67% to 90.02% without changing a single model prediction.')
para('We resampled test records within each group and paired training seeds with replacement, sharing each draw across objectives. We recomputed each seed minimum, then averaged paired differences. Intervals omit uncertainty from training sample selection, split choice and hyperparameters. The dashboard shows only variation across training seeds.')
head('9   Limits and next experiment')
para('Two groups and a fixed split provide limited evidence about new populations. A single penalty schedule and adversary step size may underserve either method. Next, vary splits and tune with nested validation under equal compute budgets. Evaluate group-by-label training and report precision alongside recall. Do not use these models for decisions about people.')
head('References and data')
refs=[('1','Sagawa et al. Distributionally Robust Neural Networks for Group Shifts. ICLR 2020.','https://arxiv.org/abs/1911.08731'),('2','Arjovsky et al. Invariant Risk Minimization. 2019.','https://arxiv.org/abs/1907.02893'),('3','Cortez et al. Wine Quality. UCI, 2009. DOI 10.24432/C56S3T.','https://doi.org/10.24432/C56S3T'),('4','Becker and Kohavi. Adult. UCI, 1996. DOI 10.24432/C5XW20.','https://doi.org/10.24432/C5XW20')]
for i,title,url in refs:
    text(42,y,'['+i+']  '+title,9.6,F,teal);c.linkURL(url,(42,y-3,550,y+10));y-=15
caption('Data licensed under CC BY 4.0. Derived splits and labels are described on page 2. Code, predictions and run-level results accompany this report.')
check()
c.save()
