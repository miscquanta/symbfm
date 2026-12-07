# Adapted from SymbNet (https://github.com/mrnucleation/SymbNet).
import sys
import os
from time import time
import numpy as np
import warnings
import functions
from FF_LJTS_Model import ForcefieldModel
import math
import tensorflow as tf
from tensorflow import keras


met = "Ag"
activation_funcs = {
'pair':
[[
*[functions.Pow(power=-14.0)] * 1,
*[functions.Pow(power=-12.0)] * 1,
*[functions.Pow(power=-10.0)] * 1,
*[functions.Pow(power=-9.0)] * 1,
*[functions.Pow(power=-8.0)] * 1,
*[functions.Pow(power=-7.0)] * 1,
*[functions.Pow(power=-6.0)] * 1,
*[functions.Pow(power=-1.0)] * 1,
*[functions.NegExp()] * 1,
],
[
*[functions.Identity()] * 1,
*[functions.NegExp()] * 1,
]
],
'density':
[[
*[functions.Pow(power=-8.0)] * 1,
*[functions.Pow(power=-7.0)] * 1,
*[functions.Pow(power=-6.0)] * 1,
*[functions.Pow(power=-5.0)] * 1,
*[functions.Pow(power=-1.0)] * 1,
*[functions.NegExp()] * 1,
],
],
'embedding':
[[
*[functions.Sqrt()] * 1,
*[functions.Square()] * 1,
*[functions.Pow(power=3.0)] * 1,
*[functions.Pow(power=4.0)] * 1,
*[functions.Identity()] * 1,
]]
}

zonewidth = 0.25
xhigh = zonewidth/2.0
xlow = -zonewidth/2.0

print("Using a Deadzone of width: %s"%(zonewidth))
print("Deadzone low/high: %s, %s"%(xlow, xhigh))
def deadzone(par, xlo, xhi):
    if par >= xhi:
        return par-xhi, 1
    elif par <= xlo:
        return par-xlo, 1
    else:
        return 0.0, 0

def inv_deadzone(par, xlo, xhi):
    if par > 0:
        return par+xhi
    elif par < 0:
        return par+xlo
    else:
        return 0.0
    
RCUT = 4.00
R_CUT_MAX = 8.208712722296
workdir = f"./"

data_order = ["bulk", "EOS", "surface"]

if not os.path.exists(workdir+"Ag_TestData.npz"):
    # npz files absent: build them from ../data/xyz/Ag.xyz
    from make_npz import build
    build("Ag", "../data/xyz", workdir)

test_fusedstruct = np.load(workdir+"Ag_TestData.npz")
test_exactlist = np.load(workdir+"Ag_TestEnergies.npz")
test_atomcount = np.load(workdir+"Ag_TestSizes.npz")
train_fusedstruct = np.load(workdir+"Ag_TrainData.npz")
train_exactlist = np.load(workdir+"Ag_TrainEnergies.npz")
train_atomcount = np.load(workdir+"Ag_TrainSizes.npz")
dummymodel = ForcefieldModel(rcut=RCUT, symbasis=activation_funcs, maxatoms=2)


curweight = dummymodel.get_npweights()
nParameters = 0
for i, row in enumerate(curweight):
    nParameters += row.size
print("Number of Parameters in the Model: %s"%(nParameters))

# min_en = min([float(min(exactlist)),float(min(testexactlist))])

x_train_EOS = tf.Variable(train_exactlist[f"EOS"], dtype=tf.float32)
x_data_train_EOS =  tf.Variable(train_fusedstruct[f"EOS"], dtype=tf.float32)
atomcount_train_EOS = tf.Variable(train_atomcount[f"EOS"], dtype=tf.float32)
train_size_EOS = int(tf.size(atomcount_train_EOS).numpy())
maxsize_EOS = int(max(atomcount_train_EOS).numpy())

x_train_sur = tf.Variable(train_exactlist[f"surface"], dtype=tf.float32)
x_data_train_sur = tf.Variable(train_fusedstruct[f"surface"], dtype=tf.float32)
atomcount_train_sur = tf.Variable(train_atomcount[f"surface"], dtype=tf.float32)
train_size_sur = int(tf.size(atomcount_train_sur).numpy())
maxsize_sur = int(max(atomcount_train_sur).numpy())

x_train = tf.Variable(train_exactlist[f"bulk"], dtype=tf.float32)
x_data_train = tf.Variable(train_fusedstruct[f"bulk"], dtype=tf.float32)
atomcount_train = tf.Variable(train_atomcount[f"bulk"], dtype=tf.float32)
train_size = int(tf.size(atomcount_train).numpy())
maxsize = int(max(atomcount_train).numpy())

x_test_EOS = tf.Variable(test_exactlist[f"EOS"], dtype=tf.float32)
x_data_test_EOS =  tf.Variable(test_fusedstruct[f"EOS"], dtype=tf.float32)
atomcount_test_EOS = tf.Variable(test_atomcount[f"EOS"], dtype=tf.float32)
test_size_EOS = int(tf.size(atomcount_test_EOS).numpy())
maxsize_EOS = int(max(atomcount_test_EOS).numpy())

x_test = tf.Variable(test_exactlist[f"bulk"], dtype=tf.float32)
x_data_test = tf.Variable(test_fusedstruct[f"bulk"], dtype=tf.float32)
atomcount_test = tf.Variable(test_atomcount[f"bulk"], dtype=tf.float32)
test_size = int(tf.size(atomcount_test).numpy())
maxsize = int(max(atomcount_test).numpy())

#========================================================
def get_eam_equations(equation):
    
    a,b,c = equation
    
    pair_symb = str(a).replace("exp", "math.exp").replace("sqrt", "math.sqrt").replace("cos", "math.cos").replace("sin", "math.sin")
    dens_symb = str(b).replace("exp", "math.exp").replace("sqrt", "math.sqrt").replace("cos", "math.cos").replace("sin", "math.sin")
    embed_symb = str(c).replace("exp", "math.exp").replace("sqrt", "math.sqrt").replace("cos", "math.cos").replace("sin", "math.sin")
    
    return pair_symb, dens_symb, embed_symb


#========================================================
def split_top_level_terms(expr):
    
    terms, current, depth, i = [], '', 0, 0
    while i < len(expr):
        ch = expr[i]
        if ch == '(': depth += 1
        elif ch == ')': depth -= 1
        elif ch in '+-' and depth == 0:
            if i > 0 and expr[i-1].lower() == 'e' and i+1 < len(expr) and expr[i+1].isdigit():
                current += ch; i += 1; continue
            if current.strip(): terms.append(current.strip())
            current = ch; i += 1; continue
        current += ch
        i += 1
    if current.strip(): terms.append(current.strip())
        
    return terms
    
#========================================================
def nplossfunc(y_predict, y_target):
    if np.any(tf.math.is_nan(y_predict)):
        return 1e18
    err = y_predict - y_target
    errmax = tf.math.reduce_max(err)
    err = tf.math.subtract(err, errmax)
    score = tf.math.square(err)
    score = tf.math.reduce_mean(score)
    score = score.numpy()
    return score
#========================================================
def rmse(y_predict, y_target, numpyout=True):
    if np.any(tf.math.is_nan(y_predict)):
        if numpyout:
            return 1e18
        else:
            print(y_predict)
            return tf.constant(1e18)
    err = y_predict - y_target
    err = tf.math.square(err)
    err = tf.math.reduce_mean(err)
    score = tf.math.sqrt(err)
    if numpyout:
        return score.numpy()
    else:
        return score
#========================================================
def mae(y_predict, y_target, numpyout=True):
    if np.any(tf.math.is_nan(y_predict)):
        if numpyout:
            return 1e18
        else:
            print(y_predict)
            return tf.constant(1e18)
    err = y_predict - y_target
    err = tf.math.abs(err)
    score = tf.math.reduce_mean(err)
    if numpyout:
        return score.numpy()
    else:
        return score
    
#========================================================
def runsim(parameters, verbose=False, usemask=True, upcutoffval = 10.0):

    upd_upcutoffval = upcutoffval + zonewidth/2
    parameters_without_update = parameters
    parameters = [x if abs(x) <= upd_upcutoffval else 0 for x in parameters]
    
    starttime = time()
    model = ForcefieldModel(rcut=RCUT, symbasis=activation_funcs, maxatoms=maxsize)
    if usemask:
        maskedweights = [deadzone(x, xlow, xhigh) for x in parameters]
        maskedweights, parmask = list(map(list, zip(*maskedweights)))
        maskcnt = sum(parmask)
    else:
        maskedweights = parameters
        maskcnt = 0

    curweight = model.get_npweights()
    cnt = -1
    for i, row in enumerate(curweight):
        for j, x in np.ndenumerate(row):
            cnt += 1
            curweight[i][j] = maskedweights[cnt]
    model.set_npweights(curweight)

    if verbose:
        model.pretty_output()
    cnt = 0
    equation = model.pretty_output()
    #print(equation)

    equation_point = 1.0+sum([len(str(x))*len(split_top_level_terms(str(x))) for x in list(equation)])*10**-7

    if verbose:
        print(f"equation point total = {str(equation_point)}")
    with warnings.catch_warnings():    
        warnings.filterwarnings('ignore', r'overflow encountered in')
        warnings.filterwarnings('ignore', r'overflow encountered in reduce')
        warnings.filterwarnings('ignore', r'invalid value encountered in true_divide')
        warnings.filterwarnings('ignore', r'Input contains NaN')

        with tf.device('/GPU:0'):
            
            model.maxatoms = maxsize_EOS
            model.dummyvec = tf.ones((model.maxatoms,1),dtype=tf.dtypes.float32)
            result_EOS = model(x_data_train_EOS, atomcount_train_EOS, R_CUT_MAX)

            model.maxatoms = maxsize_sur
            model.dummyvec = tf.ones((model.maxatoms,1),dtype=tf.dtypes.float32)
            result_sur = model(x_data_train_sur, atomcount_train_sur, R_CUT_MAX)
        
            model.maxatoms = maxsize
            model.dummyvec = tf.ones((model.maxatoms,1),dtype=tf.dtypes.float32)
            result = model(x_data_train, atomcount_train, R_CUT_MAX)

            y_train = result[0]
            y_train_EOS = result_EOS[0]
            y_train_sur = result_sur[0]

            rmse_bulk = rmse(x_train, y_train)
            rmse_EOS = rmse(x_train_EOS, y_train_EOS)
            rmse_sur = rmse(x_train_sur, y_train_sur)
                         
            rmsescore = 10*rmse_bulk + 10*rmse_sur + 10*rmse_EOS
            
            try:
                if tf.math.reduce_any(tf.math.less(result[3], 0)):
                    embed_check = 1e10
                # elif ted_f.math.reduce_any(tf.math.less(result[4], 0)):
                #     embcheck = 1e10
                else:
                    embed_check = 0.0
            except:
                embed_check = 1e10
                
            for res in result[2]:
                if float(res) <= 0.0:
                    pairscore = 1e10
                else:
                    pairscore = 0.0
                    
            for res in result[1]:
                if float(res) >= 0.0:
                    embedscore = 1e10
                else:
                    embedscore = 0.0
                    
            score = rmsescore*equation_point + embed_check + pairscore + embedscore
            
            score_loss = nplossfunc(result[0], x_train) 
            score_for_opt = (score*score_loss)**(1/2)
            
            if verbose:
                
                maescore = mae(result[0], x_train)
                print("Train MAE: %s, Train RMSE: %s"%(maescore, rmsescore))


    if verbose:
        with open("corr_train.dat", "w") as outfile:
            for e_trial, e_ref in zip(result_sur[0].numpy(), x_data_train_sur.numpy()):
                outfile.write("%s %s\n"%(e_trial, e_ref))
            for e_trial, e_ref in zip(result_EOS[0].numpy(), x_data_train_EOS.numpy()):
                outfile.write("%s %s\n"%(e_trial, e_ref))
            for e_trial, e_ref in zip(result[0].numpy(), x_data_train.numpy()):
                outfile.write("%s %s\n"%(e_trial, e_ref))
        print('start', result[0], 'end')
        
    # if not verbose:
    #     with open("train_predicted.dat", "a") as outfile:
    #         if math.isnan(float(result[0][0].numpy())):
    #             outstr = ' '.join('nan' for i in range(int(BookKeep[2])+int(BookKeep[5])))
    #         else:
    #             outstr = ' '.join([str(float(x.numpy())) for x in result[0]])
    #         outfile.write('%s \n'%(outstr))

    if np.isinf(score) or np.isnan(score):
        score = 1e18

    if score > 1e18:
        score = 1e18
        testscore = 1e18
        # if not verbose:
        #     with open("test_predicted.dat", "a") as outfile:
        #         outstr = ' '.join('1e18' for i in range(int(BookKeep[1])+int(BookKeep[4])))
        #         outfile.write('%s \n'%(outstr))
    else:
        with tf.device('/GPU:0'):

            model.maxatoms = maxsize_EOS
            model.dummyvec = tf.ones((model.maxatoms,1),dtype=tf.dtypes.float32)
            result_EOS = model(x_data_test_EOS, atomcount_test_EOS, R_CUT_MAX)
        
            model.maxatoms = maxsize
            model.dummyvec = tf.ones((model.maxatoms,1),dtype=tf.dtypes.float32)
            result = model(x_data_test, atomcount_test, R_CUT_MAX)

            y_test = result[0]
            y_test_EOS = result_EOS[0]

            rmse_bulk = rmse(x_test, y_test)
            rmse_EOS = rmse(x_test_EOS, y_test_EOS)
            
            rmsescore = ((rmse_bulk**2+rmse_EOS**2)/3)**(1/2)
            
            testscore = rmsescore*equation_point
            testscore_loss = nplossfunc(result[0], x_test)
            
            if verbose:
                maescore = mae(result[0], x_test)
                print("Test MAE: %s, Test RMSE: %s"%(maescore, rmsescore))
                
            # if not verbose:
            #     with open("test_predicted.dat", "a") as outfile:
            #         if math.isnan(float(testresult[0][0].numpy())):
            #             outstr = ' '.join('nan' for i in range(int(BookKeep[1])+int(BookKeep[4])))
            #         else:
            #             outstr = ' '.join([str(float(x.numpy())) for x in testresult[0]])   
            #             outfile.write('%s \n'%(outstr))
    if np.isinf(testscore) or np.isnan(testscore):
        testscore = 1e18

    if testscore > 1e18:
        testscore = 1e18

    if verbose:
        with open("corr_test.dat", "w") as outfile:
            for e_trial, e_ref in zip(result_EOS[0].numpy(), x_data_test_EOS.numpy()):
                outfile.write("%s %s\n"%(e_trial, e_ref))
            for e_trial, e_ref in zip(result[0].numpy(), x_data_test.numpy()):
                outfile.write("%s %s\n"%(e_trial, e_ref))

    frac_test = 0.2
    frac_train = 0.8
        
    totalscore = (frac_test*testscore + frac_train*score)
    

    endtime = time()
    tf.keras.backend.clear_session()
    print("Score: %s, Runtime: %s"%(score, endtime-starttime))
    if not verbose:
        with open("dumpfile.dat", "a") as outfile:
            outstr = ' '.join([str(x) for x in parameters])
            outfile.write('%s | %s | %s | %s | %s | %s \n'%(outstr, testscore, score, totalscore, score_loss, score_for_opt))
        with open("dumpfile_mask.dat", "a") as outfile:
            outstr = ' '.join([str(x) for x in parameters_without_update])
            outfile.write('%s | %s | %s | %s | %s | %s \n'%(outstr, testscore, score, totalscore, score_loss, score_for_opt))

        with open("equations_print-eq.dump", "a") as outfile:
            outfile.write(' %s | %s | %s \n'%(equation[0], equation[1], equation[2]))
            
    else:
        print("Score:%s"%(score))
        
    return score
#========================================================
def tf_minimize(parameters, learn_rate=5.0e-3 ,nepoch = 200, usemask=True):
    starttime = time()
    model = ForcefieldModel(rcut=RCUT, symbasis=activation_funcs, maxatoms=maxsize)
    if usemask:
        maskedweights = [deadzone(x, xlow, xhigh) for x in parameters]
        maskedweights, parmask = list(map(list, zip(*maskedweights)))
        maskcnt = sum(parmask)
    else:
        maskedweights = parameters
        maskcnt = 0
        parmask = []

    # startscore = runsim(maskedweights, usemask=False)

    curweight = model.get_npweights()
    tfmask = model.get_npweights()
    cnt = -1
    for i, row in enumerate(curweight):
        for j, x in np.ndenumerate(row):
            cnt += 1
            curweight[i][j] = maskedweights[cnt]
            if usemask:
                tfmask[i][j] = round(float(parmask[cnt]))
    if usemask:
        for i, layer in enumerate(tfmask):
            tfmask[i] = tf.constant(layer)


    model.set_npweights(curweight)
    optimizer = keras.optimizers.Adam(learning_rate=learn_rate)
    epochs = nepoch
    trainweights = model.get_weights()
    for epoch in range(epochs):
        timestart = time()
        with tf.device('/GPU:0'):
            with tf.GradientTape() as tape:
                tape.watch(trainweights)
                # result = model(fusedstruct, atomcount, R_CUT_MAX)
                
                # try:
                #     if tf.math.reduce_any(tf.math.less(result[3], 0)):
                #         embed_check = 1e10
                #     else:
                #         embed_check = 0.0
                # except:
                #     embed_check = 1e10
                    
                # for res in result[2]:
                #     if float(res) <= 0.0:
                #         pairscore = 1e10
                #     else:
                #         pairscore = 0.0
                        
                # for res in result[1]:
                #     if float(res) >= 0.0:
                #         embedscore = 1e10
                #     else:
                #         embedscore = 0.0
                
                model.maxatoms = maxsize_EOS
                model.dummyvec = tf.ones((model.maxatoms,1),dtype=tf.dtypes.float32)
                result_EOS = model(x_data_train_EOS, atomcount_train_EOS, R_CUT_MAX)
    
                model.maxatoms = maxsize_sur
                model.dummyvec = tf.ones((model.maxatoms,1),dtype=tf.dtypes.float32)
                result_sur = model(x_data_train_sur, atomcount_train_sur, R_CUT_MAX)
            
                model.maxatoms = maxsize
                model.dummyvec = tf.ones((model.maxatoms,1),dtype=tf.dtypes.float32)
                result = model(x_data_train, atomcount_train, R_CUT_MAX)
    
                y_train = result[0]
                y_train_EOS = result_EOS[0]
                y_train_sur = result_sur[0]
    
                rmse_bulk = rmse(x_train, y_train)
                rmse_EOS = rmse(x_train_EOS, y_train_EOS)
                rmse_sur = rmse(x_train_sur, y_train_sur)
                             
                loss_value = 10*rmse(x_train, y_train, numpyout=False) + 10*rmse(x_train_sur, y_train_sur, numpyout=False) + 10*rmse(x_train_EOS, y_train_EOS, numpyout=False)
                
            grads = tape.gradient(loss_value, trainweights)
            for i, layer in enumerate(zip(grads, trainweights, tfmask)):
                glayer, wlayer, mlayer = layer
                glayer = tf.math.multiply(glayer, mlayer)
                grads[i] = tf.where(tf.math.is_nan(glayer), 0.0, glayer)
            optimizer.apply_gradients(zip(grads, trainweights))
        timeend = time()
        print("Training loss at step %d: %.4f, time:%s"
                    % (epoch, float(loss_value),timeend-timestart)
                )
        if epoch%2 == 0:
            curweight = model.get_npweights()
            cnt = -1
            endparameters = []
            endmasked = []
            for i, row in enumerate(curweight):
                for j, x in np.ndenumerate(row):
                    endparameters.append(curweight[i][j])
                    endmasked.append(inv_deadzone(curweight[i][j], xlow, xhigh))
            endmasked = np.array(endmasked)
            endmasked = np.where(endmasked == 0.0, parameters, endmasked)
            score = runsim(endmasked, usemask=True)

    curweight = model.get_npweights()
    cnt = -1
    endparameters = []
    endmasked = []
    for i, row in enumerate(curweight):
        for j, x in np.ndenumerate(row):
            endparameters.append(curweight[i][j])
            endmasked.append(inv_deadzone(curweight[i][j], xlow, xhigh))

    endmasked = np.array(endmasked)
    endmasked = np.where(endmasked == 0.0, parameters, endmasked)
    score = runsim(endmasked,verbose=True, usemask=True)
    endtime = time()
    return score, endmasked
#========================================================
if __name__ == "__main__":
    import sys
    filename = sys.argv[1]
    par = []
    with open(filename, 'r') as parfile:
        for line in parfile:
            newpar = float(line.split()[0])
            par.append(newpar)
    score = runsim(par, verbose=True, usemask=True)


