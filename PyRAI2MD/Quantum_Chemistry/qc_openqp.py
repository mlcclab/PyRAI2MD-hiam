######################################################
#
# PyRAI2MD 2 module for OpenQP interface (SOC are available with use_hpc = -1 or 1)
#
# Author Jingbai Li
# Apr 22 2024
#
######################################################

import os
import sys
import subprocess
import shutil
import numpy as np

from PyRAI2MD.Utils.coordinates import openqp_coord
from PyRAI2MD.Utils.coordinates import openqp_coord2list
from PyRAI2MD.Utils.coordinates import print_coord
from PyRAI2MD.Utils.coordinates import print_charge


class OpenQP:
    """ OpenQP single point calculation interface instance class based on disk I/O

        Parameters:          Type:
            keywords         dict         keywords dict
            job_id           int          calculation index

        Attribute:           Type:
            natom            int         number of atoms.
            nstate           int         number of electronic states
            nnac             int         number of non-adiabatic couplings
            nsoc             int         number of spin-orbit couplings
            state            int         the current state
            activestate      int         compute gradient only for the current state
            ci               list        number of state per spin multiplicity
            mult             list        spin multiplicity
            nac_coupling     list        non-adiabatic coupling pairs
            soc_coupling     list        spin-orbit coupling pairs
            keep_tmp         int  	     keep the Molcas calculation folders (1) or not (0).
            verbose          int	     print level.
            project          str	     calculation name.
            workdir          str	     OpenQP calculation folder.
            openqp           str	     OpenQP_ROOT environment variable, executable folder.
            nproc            int	     number of CPUs for parallelization
            use_hpc          int	     use HPC (1) for calculation like SLURM
                                         or run calculation in memory (0)
                                         or run calculation based on IO (-1)

        Functions:           Returns:
            train            self        fake function
            load             self        fake function
            appendix         self        fake function
            evaluate         self        run single point calculation

    """

    Runner = None

    def __init__(self, keywords=None, job_id=None, runtype='qm_high_mid_low'):
        self.runtype = runtype
        self.nstate = 0
        self.nnac = 0
        self.nac_coupling = []
        self.ci = []
        self.mult = []
        self.nsoc = 0
        self.soc_coupling = []
        self.state = 0
        self.activestate = 0
        self.jobtype = keywords['control']['jobtype']
        self.nactype = keywords['md']['nactype']
        variables = keywords['openqp']
        self.guess_type = variables['guess_type']
        self.align_mo = variables['align_mo']
        self.method = variables['method']
        self.keep_tmp = variables['keep_tmp']
        self.verbose = variables['verbose']
        self.project = variables['openqp_project']
        self.workdir = variables['openqp_workdir']
        self.openqp = variables['openqp']
        self.nproc = variables['threads']
        self.activestate = 0
        self.back_door_data = None
        use_hpc = variables['use_hpc']
        self.use_hpc = use_hpc

        ## check calculation folder
        ## add index when running in adaptive sampling
        if job_id is not None:
            if job_id == 'Read':
                self.workdir = self.workdir
            else:
                self.workdir = '%s/tmp_OpenQP-%s' % (self.workdir, job_id)
        else:
            self.workdir = '%s/tmp_OpenQP' % self.workdir

        ## make calculation folder
        if not os.path.exists(self.workdir):
            os.makedirs(self.workdir)

        ## read openqp input template
        self.input_dict = self._read_openqp()

        ## set openqp run functions
        if use_hpc == 1:
            self._init_hpc()
            self._write_openqp = self._write_openqp_io
            self._run_openqp = self._run_openqp_hpc
            self._read_data = self._read_data_io
        elif use_hpc == 0:
            self._init_mem()
            self._write_openqp = self._write_openqp_mem
            self._run_openqp = self._run_openqp_mem
            self._read_data = self._read_data_mem
        elif use_hpc == -1:
            self._init_io()
            self._write_openqp = self._write_openqp_io
            self._run_openqp = self._run_openqp_io
            self._read_data = self._read_data_io

    def _read_openqp(self):
        # read openqp input file as dictf
        if os.path.exists('%s.openqp' % self.project):
            with open('%s.openqp' % self.project, 'r') as template:
                ld_input = template.read()
        else:
            ld_input = ''

        ld_input = ld_input.split('[')
        input_dict = {}
        for section in ld_input:

            if len(section) == 0:
                continue

            section_name, keyvals = section.split(']')
            keyvals = keyvals.splitlines()
            input_dict[section_name] = {}

            for keyval in keyvals:

                if len(keyval) == 0:
                    continue

                key, val = keyval.split('=')
                input_dict[section_name][key] = val

        # assign requisite values
        for key in ['input', 'guess', 'properties', 'nac']:  # add soc later
            if key not in input_dict.keys():
                input_dict[key] = {}

        if self.jobtype == 'md' and self.align_mo:
            runtype = 'prop'
        else:
            runtype = 'data'

        input_dict['input']['runtype'] = runtype
        input_dict['input']['system'] = '%s/%s.xyz' % (self.workdir, self.project)
        input_dict['input']['method'] = self.method
        input_dict['guess']['type'] = self.guess_type
        input_dict['guess']['file'] = '%s/guess.json' % self.workdir
        input_dict['guess']['continue_geom'] = 'false'
        input_dict['guess']['save_mol'] = 'true'
        input_dict['properties']['export'] = 'true'
        input_dict['properties']['title'] = self.project
        # note: default [nac]dt is 1, nacme will be divided by dt in FSSH

        if self.nactype == 'dcm':
            input_dict['properties']['nac'] = 'nacme'
        elif self.nactype == 'nac':
            input_dict['properties']['nac'] = 'nac'
        else:
            input_dict['properties']['nac'] = 'false'

        return input_dict

    def _init_hpc(self):
        ## read slurm template from .slurm files
        if os.path.exists('%s.slurm' % self.project):
            with open('%s.slurm' % self.project, 'r') as template:
                submission = template.read()
        else:
            sys.exit('\n  FileNotFoundError\n  OpenQP: looking for submission file %s.slurm' % self.project)

        self.runscript = """%s

export OPENQP_PROJECT=%s
export OPENQP_WORKDIR=%s
export OPENQP_ROOT=%s
export OMP_NUM_THREADS=%s

cd $OPENQP_WORKDIR

openqp ${OPENQP_PROJECT}.inp --nompi

""" % (
            submission,
            self.project,
            self.workdir,
            self.openqp,
            self.nproc,
        )

        ## write hps runscript
        with open('%s/%s.sbatch' % (self.workdir, self.project), 'w') as out:
            out.write(self.runscript)

    def _init_io(self):

        self.runscript = """
export OPENQP_PROJECT=%s
export OPENQP_WORKDIR=%s
export OPENQP_ROOT=%s
export OMP_NUM_THREADS=%s

cd $OPENQP_WORKDIR

openqp ${OPENQP_PROJECT}.inp --nompi

""" % (
            self.project,
            self.workdir,
            self.openqp,
            self.nproc,
        )

        ## write io runscript
        with open('%s/%s.sh' % (self.workdir, self.project), 'w') as out:
            out.write(self.runscript)

    def _init_mem(self):
        ## initialize openqp in memory for local calculation
        os.environ['OPENQP_ROOT'] = self.openqp
        os.environ['OMP_NUM_THREADS'] = str(self.nproc)
        self.input_dict['properties']['back_door'] = 'true'

    def _setup_openqp(self, x, q=None):
        ## clean calculation folder
        os.system("rm %s/*.log > /dev/null 2>&1" % self.workdir)
        # os.system("rm %s/*.json > /dev/null 2>&1" % self.workdir)
        os.system("rm %s/*.energies* %s/energies* > /dev/null 2>&1" % (self.workdir, self.workdir))
        os.system("rm %s/*.grad_* %s/grad_* > /dev/null 2>&1" % (self.workdir, self.workdir))
        os.system("rm %s/*.nacme* %s/nacme* > /dev/null 2>&1" % (self.workdir, self.workdir))
        os.system("rm %s/*.dcme* %s/dcme* > /dev/null 2>&1" % (self.workdir, self.workdir))
        os.system("rm %s/*.nac_* %s/nac_* > /dev/null 2>&1" % (self.workdir, self.workdir))
        os.system("rm %s/*.soc_* %s/soc_* %s/*.socme %s/socme > /dev/null 2>&1" % ((self.workdir,) * 4))

        ## setup input
        self._write_openqp(x, q)

    def _write_openqp_io(self, x, q=None):
        ## write openqp input file for I/O calculation
        charge = print_charge(q, 'Q')

        if self.activestate == 1:
            self.input_dict['properties']['grad'] = '%s' % self.state
        else:
            self.input_dict['properties']['grad'] = ','.join(['%s' % (x + 1) for x in range(self.nstate)])

        if self.method == 'hf':
            self.input_dict['properties']['grad'] = '0'

        elif len(self.ci) > 1:
            ## a two-ladder run publishes the singlet and the triplet manifold side by side,
            ## so the selectors are grad_s and grad_t, and grad carries no state. Left empty,
            ## because a run with no selector of its own takes the states of grad as its own.
            self.input_dict['properties']['grad'] = ''

            if self.activestate == 1:
                sin_grad = '%s' % self.state if self.state <= self.ci[0] else ''
                tri_grad = '%s' % (self.state - self.ci[0]) if self.state > self.ci[0] else ''

                if self.nsoc == 0:
                    ## a ladder without a request is not solved, and its energies are not published
                    sin_grad = sin_grad if sin_grad else '1'
                    tri_grad = tri_grad if tri_grad else '1'
            else:
                sin_grad = ','.join(['%s' % (x + 1) for x in range(self.ci[0])])
                tri_grad = ','.join(['%s' % (x + 1) for x in range(self.ci[1])])

            self.input_dict['properties']['grad_s'] = sin_grad
            self.input_dict['properties']['grad_t'] = tri_grad
            self.input_dict['properties']['soc'] = 'true' if self.nsoc > 0 else 'false'

        if self.nactype == 'nac':
            self.input_dict['nac']['states'] = ','.join(['%s %s' % (x[0] + 1, x[1] + 1) for x in self.nac_coupling])

        ## save input file
        si_input = ''
        for section, section_dict in self.input_dict.items():
            si_input += '[%s]\n' % section
            for key, val in section_dict.items():
                si_input += '%s=%s\n' % (key, val)
            si_input += '\n'

        with open('%s/%s.inp' % (self.workdir, self.project), 'w') as out:
            out.write(si_input)

        ## save xyz file
        natom = len(x)
        xyz = '%s\n\n%s' % (natom, print_coord(x))

        with open('%s/%s.xyz' % (self.workdir, self.project), 'w') as out:
            out.write(xyz)

        ## copy orbital files
        if os.path.exists('%s/%s.json' % (self.workdir, self.project)) is True:
            shutil.copy2('%s/%s.json' % (self.workdir, self.project), '%s/guess.json' % self.workdir)
        else:
            if os.path.exists('%s.json' % self.project) is True:
                shutil.copy2('%s.json' % self.project, '%s/guess.json' % self.workdir)

    def _write_openqp_mem(self, x, q=None):
        ## prepare openqp input dict for in-memory calculation
        self._write_openqp_io(x, q)

    def _run_openqp_hpc(self):
        ## run openqp via HPC
        maindir = os.getcwd()
        os.chdir(self.workdir)
        subprocess.run(['sbatch', '-W', '%s/%s.sbatch' % (self.workdir, self.project)])
        os.chdir(maindir)

    def _run_openqp_io(self):
        ## run openqp via I/O
        maindir = os.getcwd()
        os.chdir(self.workdir)
        subprocess.run(['bash', '%s/%s.sh' % (self.workdir, self.project)])
        os.chdir(maindir)

    def _run_openqp_mem(self):
        ## initialize pyoqp if not initialized
        if self.Runner is None:
            from oqp.pyoqp import Runner
            self.__class__.Runner = Runner

        pyoqp = self.Runner(project=self.project,
                            input_file='%s/%s.inp' % (self.workdir, self.project),
                            input_dict=self.input_dict,
                            log='%s/%s.log' % (self.workdir, self.project),
                            silent=1,
                            usempi=False)

        ## run openqp in memory
        maindir = os.getcwd()
        os.chdir(self.workdir)
        pyoqp.back_door(self.back_door_data)
        pyoqp.run()
        self.results = pyoqp.results()
        os.chdir(maindir)

    def _export_file(self, name):
        ## OpenQP 1.4 prefixes exports with [properties] title, which PyRAI2MD
        ## sets to the project name; prefer it over the legacy bare name
        path = '%s/%s.%s' % (self.workdir, self.project, name)
        if os.path.exists(path):
            return path

        path = '%s/%s' % (self.workdir, name)
        return path if os.path.exists(path) else None

    def _read_data_io(self, natom):
        ## read OpenQP output and pack data

        if not os.path.exists('%s/%s.log' % (self.workdir, self.project)):
            return [], np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1)

        with open('%s/%s.log' % (self.workdir, self.project), 'r') as out:
            log = out.read().splitlines()

        coord = []
        for n, line in enumerate(log):
            if 'Cartesian Coordinate in Angstrom' in line:
                coord = openqp_coord(log[n + 4: n + 4 + natom])
                break

        ## pack energy, only includes the requested states by self.nstate
        energy = []
        gradient = []

        if self.method == 'hf':
            path = self._export_file('energies')
            if path is not None:
                energy = np.loadtxt(path).reshape(-1)[0:1]  # pick the first

            path = self._export_file('grad_0')
            if path is not None:
                g = np.loadtxt(path)
            else:
                g = [[0, 0, 0] for _ in range(natom)]

            gradient.append(g)

        else:
            if len(self.ci) > 1:
                ## pack energy and force per spin ladder, each file holds the reference state first
                for spin in range(len(self.ci)):
                    if spin < len(self.mult):
                        label = {1: 's', 3: 't', 5: 'q'}.get(int(self.mult[spin]), 's' if spin == 0 else 't')
                    else:
                        label = 's' if spin == 0 else 't'

                    path = self._export_file('energies_%s' % label)
                    if path is not None:
                        e = np.loadtxt(path).reshape(-1)
                        energy += list(e[1: self.ci[spin] + 1])  # skip the reference

                    for i in range(self.ci[spin]):
                        path = self._export_file('grad_%s_%s' % (label, i + 1))
                        if path is not None:
                            g = np.loadtxt(path)
                        else:
                            g = [[0, 0, 0] for _ in range(natom)]

                        gradient.append(g)

                energy = np.array(energy)

            else:
                path = self._export_file('energies')
                if path is not None:
                    energy = np.loadtxt(path).reshape(-1)[1: self.nstate + 1]  # skip the reference

                ## pack force
                for i in range(self.nstate):
                    path = self._export_file('grad_%s' % (i + 1))
                    if path is not None:
                        g = np.loadtxt(path)
                    else:
                        g = [[0, 0, 0] for _ in range(natom)]

                    gradient.append(g)

            gradient = np.array(gradient)

        ## pack nac
        nac = []
        if self.nactype == 'nac':
            for pair in self.nac_coupling:
                pa, pb = pair
                path = self._export_file('nac_%s_%s' % (pa + 1, pb + 1))
                if path is not None:
                    nac.append(np.loadtxt(path))
            nac = np.array(nac)

        elif self.nactype == 'dcm':
            self.nnac = self.nstate
            nac = np.zeros((self.nstate, self.nstate))
            path = self._export_file('dcme')
            if path is not None:
                dcm = np.loadtxt(path)
                for pair in self.nac_coupling:
                    pa, pb = pair
                    nac[pa, pb] = dcm[pa, pb]
                    nac[pb, pa] = dcm[pb, pa]

        ## pack soc
        soc = []
        path = self._export_file('socme')
        if len(self.soc_coupling) > 0 and path is not None:
            table = np.loadtxt(path, usecols=(0, 1, 5), ndmin=2)
            for pair in self.soc_coupling:
                s1, s2 = pair
                # assume low spin is in front of high spin (maybe generalize later)
                mask = np.logical_and(table[:, 0] == s1, table[:, 1] == s2 - self.ci[0])
                socme = float(np.sum(table[mask, 2] ** 2) ** 0.5)  # Ms = -1, 0, +1
                soc.append(socme)

        soc = np.array(soc)

        return coord, energy, gradient, nac, soc

    def _read_data_mem(self, natom):
        results = self.results
        atoms = results['atoms']
        system = results['system']
        coord = openqp_coord2list(atoms, system)

        if self.method == 'hf':
            energy = results['energy'][0:1]
            gradient = np.array(results['grad'])[0:1]
        else:
            energy = results['energy'][1:self.nstate + 1]
            gradient = np.array(results['grad'])[1:self.nstate + 1]
        dcm = np.array(results['dcm'])
        nacv = np.array(results['nac'])

        if self.nactype == 'dcm':
            self.nnac = self.nstate
            nacm = np.zeros((self.nstate, self.nstate))
            for pair in self.nac_coupling:
                pa, pb = pair
                nacm[pa, pb] = dcm[pa, pb]
                nacm[pb, pa] = dcm[pb, pa]

            nac = np.array(nacm)
        elif self.nactype == 'nac':
            nac = []
            for pair in self.nac_coupling:
                pa, pb = pair
                nac.append(nacv[pa, pb])

            nac = np.array(nac)
        else:
            nac = np.zeros(0)

        soc = np.array(results['soc'])

        if self.align_mo:
            self.back_door_data = (system, results['data'])

        self.results = None

        return coord, energy, gradient, nac, soc

    def _high(self, traj):
        ## run ORCA for high level region in QM calculation

        ## create qmmm model
        traj = traj.apply_qmmm()

        xyz = np.concatenate((traj.qm_atoms, traj.qm_coord), axis=1)
        nxyz = len(xyz)
        charge = traj.qm2_charge

        ## setup OpenQP calculation
        self._setup_openqp(xyz, charge)

        ## run OpenQP calculation
        self._run_openqp()

        ## read OpenQP output files
        coord, energy, gradient, nac, soc = self._read_data(nxyz)

        ## project force and coupling
        # jacob = traj.Hcap_jacob
        # gradient = np.array([np.dot(x, jacob) for x in gradient])
        # nac = np.array([np.dot(x, jacob) for x in nac])

        return energy, gradient, nac, soc

    def _high_mid_low(self, traj):
        ## run ORCA for high level region, middle level region, and low level region in QM calculation

        xyz = np.concatenate((traj.atoms, traj.coord), axis=1)
        nxyz = len(xyz)
        charge = traj.qm2_charge

        ## setup OpenQP calculation
        self._setup_openqp(xyz, charge)

        ## run OpenQP calculation
        self._run_openqp()

        ## read OpenQP output files
        coord, energy, gradient, nac, soc = self._read_data(nxyz)

        return energy, gradient, nac, soc

    def appendix(self, _):
        ## fake function

        return self

    def evaluate(self, traj):
        ## main function to run ORCA calculation and communicate with other PyRAI2MD modules

        ## load trajectory info
        self.ci = traj.ci
        self.mult = traj.mult
        self.nsoc = traj.nsoc
        self.soc_coupling = traj.soc_coupling
        self.nstate = traj.nstate
        self.nnac = traj.nnac
        self.nac_coupling = traj.nac_coupling
        self.state = traj.state
        self.activestate = traj.activestate

        if len(self.ci) > 1:
            ## the in-memory results carry the last solved manifold only
            if self.use_hpc == 0:
                sys.exit('\n  KeywordError\n  OpenQP: a two-ladder calculation requires use_hpc = -1 or 1!')

            ## the couplings of a manifold are published as dcme_s and dcme_t, which are not read
            if self.nactype == 'nac' or (self.nactype == 'dcm' and self.nnac > 0):
                sys.exit('\n  KeywordError\n  OpenQP: a two-ladder calculation does not read the non-adiabatic couplings!')

        ## compute properties
        energy = []
        gradient = []
        nac = []
        soc = []
        completion = 0

        if self.runtype == 'qm_high_mid_low':
            energy, gradient, nac, soc = self._high_mid_low(traj)
        elif self.runtype == 'qm_high':
            energy, gradient, nac, soc = self._high(traj)

        if len(energy) >= self.nstate and \
                len(gradient) >= self.nstate and \
                len(nac) >= self.nnac and \
                len(soc) >= self.nsoc:
            completion = 1

        ## clean up
        if self.keep_tmp == 0:
            shutil.rmtree(self.workdir)

        # update trajectory
        traj.energy = np.copy(energy)
        traj.grad = np.copy(gradient)
        traj.nac = np.copy(nac)
        traj.soc = np.copy(soc)
        traj.err_energy = None
        traj.err_grad = None
        traj.err_nac = None
        traj.err_soc = None
        traj.status = completion

        return traj

    def train(self):
        ## fake function

        return self

    def load(self):
        ## fake function

        return self

    def read_data(self, natom, ncharge):
        ## function to read the logfile
        coord, energy, gradient, nac, soc = self._read_data_io(natom)
        charge = np.zeros(0)
        cell = np.zeros(0)
        pbc = np.zeros(0)
        return coord, charge, cell, pbc, np.array(energy), np.array(gradient), np.array(nac), np.array(soc)
